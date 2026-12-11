"""Render paper figures and pilot contact sheets directly from the saved evidence."""
import csv
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from secure_diff_nas.operators import Arithmetic

DATA = ROOT / "results"
DEST = DATA / "figures"
PAPER = ROOT / "paper" / "figures"
COLORS = ["#245684", "#bf612d", "#168070", "#754386"]
MODELS = [("new_ops_static_control", "Global"), ("new_ops_layer_time", "Scheduled"),
          ("architecture_static", "Pruned, static"), ("architecture_timestep", "Pruned, scheduled")]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6, "lines.linewidth": 1.35,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def data(file):
    return json.loads((DATA / file).read_text(encoding="utf-8"))


def rows(file):
    with (DATA / file).open(encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def save(fig, name):
    DEST.mkdir(exist_ok=True)
    PAPER.mkdir(parents=True,exist_ok=True)
    fig.savefig(DEST / (name + ".pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"Creator": "Matplotlib", "Author": "", "Title": name.replace("_"," ")})
    fig.savefig(DEST / (name + ".png"), dpi=220, bbox_inches="tight", pad_inches=.04)
    shutil.copyfile(DEST / (name + ".pdf"), PAPER / (name + ".pdf"))
    plt.close(fig)


def scalar_curves():
    specs = data("operator_coefficients.json")
    ar = Arithmetic(fixed=True)
    fig, axs = plt.subplots(1, 2, figsize=(6.7, 2.15), layout="constrained")
    for ax, (a,b), family, labels, title in zip(
        axs, [(-7,7),(-7,0)], [("s_secant","s_gate","s_even"),("e_secant","e_bucket","e_cubic")],
        [("Secant","Clipped gate","Even core"),("Secant","Staircase","Truncated cubic")], ["SiLU","Exponential"]):
        x = np.linspace(a,b,1901)
        target = x/(1+np.exp(-x)) if title=="SiLU" else np.exp(x)
        for k, label, color in zip(family, labels, COLORS):
            y = ar.decode(ar.scalar(ar.encode(x), specs[k]))
            ax.plot(x, np.abs(y-target), label=label, color=color, linewidth=1.05)
        ax.set(xlabel="Input", ylabel="Absolute output error", title=title)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", color=".9", lw=.5)
    save(fig,"scalar_error")


def attention_frontier():
    costs = {r["choice"]:r for r in rows("operator_costs.csv") if r["width"]=="196" and r["family"]=="softmax"}
    errors = {r["choice"]:r for r in rows("operator_errors.csv") if r["case"]=="teacher_calibration_b196" and r["precision"]=="fx24"}
    fig,ax = plt.subplots(figsize=(3.3,2.45),layout="constrained")
    points=[]
    for e,label,col in zip(("e_secant","e_bucket","e_cubic"),("Secant exp.","Staircase exp.","Cubic exp."),COLORS):
        for i,r in enumerate(("r_secant","r_bucket","r_residual")):
            c=costs[e+"+"+r]
            x=sum(int(c[k]) for k in ("products","shifts","comparisons"))/1000
            y=float(errors[e+"+"+r]["mae"])*1e5
            ax.scatter(x,y,s=28,marker=("o","s","^")[i],color=col,edgecolor="white",lw=.35,zorder=3,
                       label=label if i==0 else None)
            points.append((x,y))
    front=[]
    for x,y in sorted(points):
        if not front or y<front[-1][1]: front.append((x,y))
    ax.plot(*zip(*front),ls="--",lw=.9,c=".45",zorder=1)
    ax.set(xlabel="Symbolic nonlinear gate count (thousands per row)",ylabel="Mean probability error (units of $10^{-5}$)")
    ax.legend(frameon=False)
    save(fig,"attention_frontier")


def model_frontier():
    groups=[("Global", [r for r in rows("global_scores.csv") if r["phase"]=="validation"],"o"),
            ("Layer and time",data("layer/validation_results.json"),"^"),
            ("Adapted topology",data("architecture/validated.json"),"s")]
    m=data("frozen_manifest.json")
    st=m["models"][m["roles"]["architecture_static"]]
    ab=data("arch_ablation/architecture_static/validation.metrics.json")
    groups.append(("Static ablation",[{**st,**ab}],"D"))
    fig,axs=plt.subplots(1,2,figsize=(6.7,2.32),layout="constrained")
    for ax,metric,label in zip(axs,("fid_std","kid"),("Canonical FID","KID")):
        points=[]
        for (g, rr, mark), col in zip(groups,COLORS):
            x=[float(r["cost"])/1e6 for r in rr]; y=[float(r[metric]) for r in rr]
            ax.scatter(x,y,s=28,marker=mark,c=col,label=g,edgecolor="white",lw=.45,zorder=3)
            points.extend(zip(x,y))
        front=[]
        for x,y in sorted(points):
            if not front or y<front[-1][1]: front.append((x,y))
        ax.plot(*zip(*front),color=".45",ls="--",lw=.8)
        ax.set(xlabel="Symbolic nonlinear gates (millions per image)",ylabel=label,yscale="log")
    axs[1].legend(frameon=False,loc="upper right")
    save(fig,"model_frontier")


def sensitivity():
    records=rows("timestep_sensitivity.csv")
    fig,ax=plt.subplots(figsize=(3.30,2.15),layout="constrained")
    x=np.arange(4)
    for field,lab,col,mark in (("eps_teacher_mse","Noise prediction vs. teacher",COLORS[0],"o"),
                               ("endpoint_mse_control","Final image vs. global control",COLORS[1],"s")):
        ax.plot(x,[float(r[field]) for r in records],marker=mark,label=lab,color=col)
    ax.set_xticks(x,["951–751","701–501","451–251","201–1"])
    ax.set(yscale="log",xlabel="Altered denoising phase (descending index)",ylabel="Mean squared error")
    ax.legend(frameon=False,loc="upper left")
    ax.grid(axis="y",which="major",color=".9",lw=.5)
    save(fig,"time_sensitivity")


def primitives():
    m=data("frozen_manifest.json")
    base=data("P3/stage_status.json")["selected"]["reference_counts"]
    labels=["FSSDM\nshape match"]
    vv=[base]
    for role,label in MODELS:
        labels.append(label.replace(", ","\n"));vv.append(m["models"][m["roles"][role]]["counts"])
    fig,ax=plt.subplots(figsize=(3.32,2.3),layout="constrained")
    x=np.arange(len(labels));bottom=np.zeros(len(labels))
    for k,l,c in zip(("Lf","Lr","Lc"),("Multiply","Rescale","Compare"),COLORS):
        v=np.array([row[k] for row in vv])/1e6
        ax.bar(x,v,bottom=bottom,label=l,color=c,width=.73);bottom+=v
    ax.set(ylabel="Symbolic nonlinear gates (millions)",ylim=(0,max(bottom)*1.20))
    ax.set_xticks(x,labels,rotation=18,ha="right")
    ax.legend(frameon=False,ncol=3,loc="upper center",columnspacing=.65,handlelength=.9)
    save(fig,"primitive_counts")


def convergence():
    records=[json.loads(v) for v in (DATA/"layer_search_history.jsonl").read_text().splitlines() if v]
    limit=next(r["eps_teacher_mse"] for r in records if r["name"]=="L1g00")
    fig,ax=plt.subplots(figsize=(3.32,2.05),layout="constrained")
    for strat,lab,col in (("guided","Guided",COLORS[0]),("random","Uniform random",COLORS[1])):
        seq=[r for r in records if r["strategy"]==strat]
        running=np.inf;curve=[]
        for r in seq:
            if r["eps_teacher_mse"]<=limit: running=min(running,r["cost"]/1e6)
            curve.append(np.nan if np.isinf(running) else running)
        ax.step(np.arange(1,len(seq)+1),curve,where="post",label=lab,color=col)
    ax.set(xlim=(1,48),xlabel="Proposals evaluated per strategy",ylabel="Best feasible symbolic gates (millions)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.legend(frameon=False)
    save(fig,"search_budget")


def sample_grid():
    m=data("frozen_manifest.json")
    packs=[DATA/"final"/m["roles"][role]/"seed42.npz" for role,_ in MODELS]
    excerpt=DEST/"matched_examples.npz"
    if all(f.is_file() for f in packs):
        panels=[]
        ids=None
        for file in packs:
            with np.load(file) as s:
                if ids is None: ids=np.array([np.flatnonzero(s["labels"]==k)[0] for k in range(10)])
                assert np.array_equal(s["labels"][ids],np.arange(10))
                panels.append(s["images"][ids])
        np.savez_compressed(excerpt,images=np.stack(panels),indices=ids,seed=42,labels=np.arange(10))
    elif excerpt.is_file():
        with np.load(excerpt) as s: panels=s["images"]; ids=s["indices"]
    else: raise FileNotFoundError("Matched seed-42 images or their signed-off excerpt required")
    fig,ax=plt.subplots(4,1,figsize=(3.32,1.8),layout="constrained")
    for a, batch, (_,label) in zip(ax,panels,MODELS):
        a.imshow(np.concatenate(list(batch),axis=1),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        a.set_ylabel(label.replace(", ","\n"),rotation=0,ha="right",va="center",fontsize=7)
        a.set(xticks=[],yticks=[]);[sp.set_visible(False) for sp in a.spines.values()]
    save(fig,"matched_digits")
    (DEST/"matched_digit_indices.json").write_text(json.dumps({"seed":42,"indices":ids.tolist(),"labels":list(range(10))}),encoding="utf-8")


def five_step_samples():
    exp=DATA/"all_approx"
    frozen=data("all_approx/frozen.json")
    seed=frozen["test_seeds"][0]
    m=frozen["model"]
    rows=[("FSSDM",exp/"test/native5"),
          ("Retrained\nnative",exp/"test/native_control"/f"seed{m['seed']}"),
          ("Student",exp/"test"/m["name"]/f"seed{m['seed']}")]
    fig,axes=plt.subplots(len(rows),1,figsize=(3.32,1.52),layout="constrained")
    ids=None
    for ax,(label,folder) in zip(axes,rows):
        with np.load(folder/f"noise{seed}.npz") as f:
            labels=f["labels"]
            first=np.array([np.flatnonzero(labels==c)[0] for c in range(10)])
            if ids is None: ids=first
            np.testing.assert_array_equal(ids,first)
            assert int(f["seed"])==seed
            digits=f["images"][first]
        ax.imshow(np.concatenate(digits,axis=1),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_ylabel(label,rotation=0,ha="right",va="center",fontsize=7)
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(False)
    save(fig,"five_step_samples")
    (DEST/"five_step_indices.json").write_text(json.dumps(dict(noise_seed=seed,training_seed=m["seed"],
          official_indices=ids.tolist(),digits=list(range(10))))+"\n",encoding="utf-8")


def pilot_sheets():
    for f in sorted((DATA/"global").glob("G*/pilot.npz")):
        with np.load(f) as s: z=np.rint(255*np.clip(s["images"][:20],0,1)).astype(np.uint8)
        Image.fromarray(z.reshape(2,10,28,28).transpose(0,2,1,3).reshape(56,280)).save(f.with_name("pilot_grid.png"))


if __name__=="__main__":
    for plot in (scalar_curves,attention_frontier,model_frontier,sensitivity,primitives,convergence,sample_grid,pilot_sheets): plot()
    if (DATA/"all_approx/plaintext_summary.json").is_file(): five_step_samples()
