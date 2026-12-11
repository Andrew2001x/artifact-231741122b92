"""Render the manuscript's tables exclusively from the persisted scientific outputs."""

import csv
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latex_table(dst,name,caption,label,columns,head,entries,wide=False):
    env="table*" if wide else "table"
    body="\n".join(" & ".join(map(str,e))+r" \\" for e in entries)
    content=("\n".join([r"\begin{"+env+"}[t]",r"\caption{"+caption+"}",r"\label{tab:"+label+"}",
              r"\centering\small",r"\setlength{\tabcolsep}{4pt}",r"\begin{tabular}{"+columns+"}",
              r"\toprule",head+r" \\",r"\midrule",body,r"\bottomrule",r"\end{tabular}",r"\end{"+env+"}"])+"\n")
    (dst/(name+".tex")).write_text(content,encoding="utf-8")


def detailed_operator_table(data,costs,errors):
    specs=read(data/"operator_coefficients.json")
    registry={r["operator_id"]:r for r in read(data/"operator_registry.json")}
    indexed={(r["choice"],r["case"],r["precision"]):r for r in errors}
    result=[]
    def domain(k):
        s=specs[k]
        if "knots" in s: return f"[{s['knots'][0]:g}, {s['knots'][-1]:g}] with explicit tails"
        if "anchors" in s: return "nonpositive max-shifted input; anchors "+str(s["anchors"])
        return "[-3,3] with linear tails"
    for c in costs:
        choice=c["choice"];family=c["family"];width=int(c["width"])
        if family=="softmax":
            exp,recip=choice.split("+");keys=[exp,recip+"_"+str(width)]
            cases=["teacher_calibration_b"+str(width),"random_b"+str(width),"extreme_equal_b"+str(width)]
        else:
            keys=[choice];cases=["teacher_variance","gain_grid","constant_near_zero_extreme_groups"] if family=="groupnorm" else ["teacher_calibration","uniform","tails"]
        for case in cases:
            fp=indexed[choice,case,"fp32"];fx=indexed[choice,case,"fx24"]
            size=width if family=="groupnorm" else 0
            degree={"constant":0,"secant":1,"tangent":1,"quadratic":2,"even":2,"gate":2,"cubic":3}
            result.append({"family":family,"variant":choice,"rows":c["rows"],"width":width,
                "local_degree_by_component":" + ".join(str(degree[specs[k]["kind"]]) for k in keys),
                "intervals":" | ".join(domain(k) for k in keys),"products":c["products"],"shifts":c["shifts"],
                "comparisons":c["comparisons"],"critical_gate_layers":c["depth"],"case":case,"mae_fp32":fp["mae"],
                "mae_fx24":fx["mae"],"max_error_fx24":fx["worst"],"row_mass_peak_fx24":fx["row_sum_max"],
                "passed_test_fixture":fx["valid"],"interval_or_fixture_scope":"gain only" if case in ("teacher_variance","gain_grid") else case,
                "fixture_elements":fx["elements"],"element_invalid_fraction":"NA (case-level checks)",
                "proposed_mapping":registry[choice]["search_eligible"],"backend_deployment":"unmeasured",
                "paper_Lf":c["paper_Lf"],"paper_Lr":c["paper_Lr"],"paper_Lc":c["paper_Lc"],
                "shape_matched_reference_Lf":int(c["paper_Lf"])+size,"shape_matched_reference_Lr":int(c["paper_Lr"])+size,
                "shape_matched_reference_Lc":c["paper_Lc"]})
    with (data/"operator_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)


def search_tables(dst,data):
    layer=read(data/"layer"/"validation_results.json")
    architecture=read(data/"architecture"/"validated.json")
    candidates=[]
    for r in layer:
        candidates.append([r["strategy"].capitalize(),r["K"],f"{r['cost']/1e6:.1f}",f"{r['fid_std']:.2f}",f"{r['class_acc']*100:.2f}"])
    latex_table(dst,"layers","Validation results for one survivor from each 16-proposal stratum. Each row uses the same 2,000 validation labels and noise draws.","layers","lrrrr",
                r"Strategy & Phases & Gates (M) & FID & Acc. (\%)",candidates)
    desc={"A32d2_decoder":"Remove decoder attention","A24d2_all":"Width 24","A32d1_all":"Depth 1"}
    values=[]
    for r in architecture:
        values.append([desc[r["name"]],f"{r['parameters']/1e6:.2f}",f"{r['cost']/1e6:.1f}",f"{r['fid_std']:.1f}",f"{100*r['class_acc']:.1f}"])
    latex_table(dst,"architecture","Three changes to the released topology, each after 300 updates under the selected schedule. M denotes millions of parameters or symbolic nonlinear gates. Scores use 2,000 validation images.","arch","lrrrr",r"Intervention & Params (M) & Gates (M) & FID & Acc. (\%)",values)
    mf=read(data/"frozen_manifest.json")
    key=mf["roles"]["ours_balanced"]
    c=mf["models"][key];g=mf["models"][mf["roles"]["new_ops_static_control"]]
    ref=read(data/"P3"/"stage_status.json")["selected"]["reference_counts"]
    gates=lambda vals,ws:sum(vals[k]*w for k,w in zip(("Lf","Lr","Lc"),ws))
    costs=[]
    for weights in ((1,1,1),(4,1,1),(1,4,1),(1,1,4)):
        v=[gates(counts,weights)/1e6 for counts in (ref,g["counts"],c["counts"])]
        costs.append([" / ".join(map(str,weights)),*(f"{n:.1f}" for n in v)])
    latex_table(dst,"weights","Sensitivity to primitive prices. Entries are weighted nonlinear gate scores in millions for 20 steps. The reference applies the published formulas to the released topology and includes the private affine transform.","weights","lrrr",
                r"$w_f / w_r / w_c$ & Reference & Global & Pruned, sched.",costs)


def final_tables(dst,data):
    if not (data/"final_summary.csv").is_file(): return
    manifest=read(data/"frozen_manifest.json")
    records={r["model_id"]:r for r in rows(data/"final_summary.csv")}
    roles=[("new_ops_static_control","Global"),("new_ops_layer_time","Scheduled"),
           ("architecture_static","Pruned, static"),("architecture_timestep","Pruned, scheduled")]
    def pm(r,k,scale,dec):
        return ("$%.*f\\,\\pm\\,%.*f$"%(dec,float(r[k+"_mean"])*scale,dec,float(r[k+"_sd"])*scale))
    quality=[];paired=[]
    for role,title in roles:
        r=records[manifest["roles"][role]]
        quality.append([title,f"{int(r['nonlinear_gate_score'])/1e6:.1f}",pm(r,"fid_source",1,2),pm(r,"fid_std",1,2),pm(r,"kid",1000,2),pm(r,"class_acc",100,2)])
        paired.append([title,pm(r,"mse_paired",1,4),pm(r,"ssim_paired",1,3),pm(r,"source_mse_real_order",1,4),pm(r,"source_ssim_real_order",1,3)])
    latex_table(dst,"final_quality","Official MNIST test results for 20-step DDIM. Each entry gives the mean and sample standard deviation over three seeds with 10,000 images each. Gates (M) are symbolic nonlinear counts per image. Class accuracy is agreement with the requested digit.","final","lrrrrr",
                r"Configuration & Gates (M) & Source FID & Canonical FID & Canonical KID $\times10^3$ & Class acc. (\%)",quality,True)
    latex_table(dst,"paired","Image-level diagnostics. Teacher pairs use the same initial state and label for the first 32 samples of each seed. Reference pairs use the official test image at the same index for all 10,000 samples. Values are means and sample standard deviations across seeds.","paired","lrrrr",
                r"Configuration & Teacher MSE & Teacher SSIM & Test-order MSE & Test-order SSIM",paired,True)
    sweep=read(data/"P6"/"stage_status.json")["step_sweep_validation"]
    latex_table(dst,"sweep","Sampling-step sensitivity for the pruned, scheduled design on 2,000 validation labels. All runs use seed 343 and the same initial images of noise.","sweep","rrrr",
                r"Steps & Canonical FID & KID $\times10^3$ & Class acc. (\%)",
                [[r["steps"],f"{r['fid_std']:.2f}",f"{r['kid']*1000:.2f}",f"{100*r['class_acc']:.2f}"] for r in sweep])
    matched=data/"matched_adaptation"/"summary.csv"
    if matched.exists():
        results=[]
        for r in rows(matched):
            results.append([r["graph"].capitalize(),r["routing"].capitalize(),pm(r,"fid_std",1,2),pm(r,"class_acc",100,2)])
        latex_table(dst,"matched","Adaptation-matched validation study. Entries give mean and sample standard deviation over three training seeds with a fixed generation seed and 2,000 validation images. Every cell uses 300 updates.","matched","llrr",
                    r"Topology & Routing & Canonical FID & Class acc. (\%)",results)


def main():
    root=Path(__file__).resolve().parents[1]
    data=root/"results"
    dst=root/"paper"/"generated"
    dst.mkdir(parents=True,exist_ok=True)
    errors=rows(data/"operator_errors.csv")
    costs=rows(data/"operator_costs.csv")
    body=[]
    for r,label in (("r_secant","Secant"),("r_bucket","Constant"),("r_residual","Redistributed")):
        name="e_cubic+"+r
        rec=next(e for e in errors if e["choice"]==name and e["precision"]=="fx24" and e["case"]=="teacher_calibration_b196")
        c=next(c for c in costs if c["choice"]==name and c["width"]=="196")
        body.append(f"{label} & {float(rec['mae'])*1e5:.2f} & {float(rec['row_sum_max'])*1e3:.3f} & {int(c['products']):,} & {int(c['shifts']):,} & {int(c['comparisons']):,} "+r"\\")
    txt=(r"""\begin{table}[t]
\caption{Q24 probability error on sampled 196-position teacher rows for the same cubic exponential. Counts cover one row, including maximum reduction. MAE is in units of $10^{-5}$, maximum absolute row-sum error in $10^{-3}$.}
\label{tab:attention}
\centering\small
\begin{tabular}{lrrrrr}
\toprule
Normalizer & MAE & Mass error & $N_f$ & $N_r$ & $N_c$\\
\midrule
"""+ "\n".join(body) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""")
    (dst/"operators.tex").write_text(txt,encoding="utf-8")
    detailed_operator_table(data,costs,errors)
    search_tables(dst,data)
    final_tables(dst,data)


if __name__=="__main__": main()
