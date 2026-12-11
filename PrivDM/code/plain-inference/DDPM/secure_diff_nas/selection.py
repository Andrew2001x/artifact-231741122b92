from pathlib import Path
import numpy as np

from .io import read,save,sha,table
from .search import Sampler,cost,global_policies


def pareto(rows):
    ordered=sorted(rows,key=lambda x:(x["cost"],x["fid_std"],x["name"]))
    result=[]
    best=float("inf")
    for row in ordered:
        if row["fid_std"]<best:
            result.append(row)
            best=row["fid_std"]
    return result


def spread(rows,limit):
    rows=sorted(rows,key=lambda r:(r["cost"],r["name"]))
    if len(rows)<=limit: return rows
    return [rows[i] for i in np.rint(np.linspace(0,len(rows)-1,limit)).astype(int)]


def ideal(rows):
    vals=np.asarray([[r["cost"],r["fid_std"]] for r in rows],dtype=float)
    scale=np.ptp(vals,axis=0)
    d=np.linalg.norm((vals-vals.min(axis=0))/np.where(scale>0,scale,1.),axis=1)
    return rows[min(range(len(rows)),key=lambda i:(d[i],rows[i]["name"]))]


def read_global(cfg,phase):
    root=Path(cfg["run_dir"])
    profile=read(root/"profile.json")
    all_p=global_policies(root)
    records=[]
    for i,p in enumerate(all_p):
        name=f"G{i:02d}"
        d=root/"global"/name
        state=read(d/"run.json")
        if state["status"]!="sampled": continue
        sf=d/f"{phase}.metrics.json"
        if not sf.exists():
            if phase=="pilot": raise ValueError("unscored pilot "+name)
            continue
        scores=read(sf)
        counts,ref=cost(cfg,profile,[{"*":p}]*cfg["steps"])
        records.append({"name":name,"policy":{"*":p},"counts":counts,"reference_counts":ref,
                        "cost":sum(counts.values()),**scores,"eps_teacher_mse":state["eps_teacher_mse"]})
    return records


def validate_global(cfg):
    root=Path(cfg["run_dir"])
    records=read_global(cfg,"pilot")
    if not records: raise RuntimeError("no feasible global pilot")
    selected=spread(pareto(records),cfg["validation_keep"])
    save(root/"global_pilot_pareto.json",pareto(records))
    save(root/"global_validation_shortlist.json",[v["name"] for v in selected])
    s=Sampler(cfg)
    ids=s.ids["validation"]
    for row in selected:
        dest=root/"global"/row["name"]/"validation.npz"
        if not dest.exists():
            s.generate([row["policy"]]*cfg["steps"],ids,s.labels[ids],cfg["seed"]+301,cfg["steps"],dest)
        print("validation sampled",row["name"],flush=True)


def freeze_global(cfg):
    root=Path(cfg["run_dir"])
    rows=read_global(cfg,"validation")
    if {r["name"] for r in rows}!=set(read(root/"global_validation_shortlist.json")):
        raise ValueError("validation scores incomplete")
    pilots=read_global(cfg,"pilot")
    frontier=pareto(rows)
    save(root/"global_pareto.json",frontier)
    choice=ideal(frontier)
    roles={"low_cost":frontier[0],"balanced":choice,"high_quality":frontier[-1]}
    save(root/"global_best_by_budget.json",roles)
    from json import dumps
    allrows=[]
    for phase,values in (("pilot",pilots),("validation",rows)):
        allrows.extend({"phase":phase,**{k:v for k,v in r.items() if k not in ("policy","counts","reference_counts")},
                        **r["counts"],"role":"new"} for r in values)
    table(root/"global_scores.csv",allrows)
    (root/"global_candidates.jsonl").write_text("".join(dumps(r)+"\n" for r in pilots))
    save(root/"P3"/"stage_status.json",{"stage":"P3","status":"complete","attempted":len(global_policies(root)),
         "sampled_pilots":len(pilots),"validated":len(rows),"failed":len(global_policies(root))-len(pilots),
         "selected":choice,"samples":{"smoke":cfg["smoke"],"pilot":cfg["pilot"],"validation":cfg["validation"]},
         "selection_hash":sha("secure_diff_nas/configs/selection.json"),"next":"search-layer"})
    print("frozen P3",choice,flush=True)
