"""Freeze discrete routes on validation and measure complete, time-routed SHARK requests."""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

from .io import read, save, sha, table
from .mpcvit_config import SEEDS, TAG, VARIANT_PREFIX
from .mpcvit_offline_cost import MODEL_FILE, VERSION
from .mpcvit_space import OfflineCost, OUT, PREVIOUS, TIMES, codes, control, options, policy_steps, route_id
from .site_selection import endpoint_calls

CIPHER=OUT/"cipher"


def now(): return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def freeze():
    if (OUT/"freeze.json").exists(): return
    sys.path.insert(0,str(Path("tools/cipher").resolve()))
    from freeze_all_approx import export_checkpoint
    pairs=read(PREVIOUS/"space.json")["pairs"]
    cost=OfflineCost(pairs); ref=control(pairs); uid=route_id(ref)
    model_hash=sha(MODEL_FILE)
    run=read(OUT/"run.json")
    if run["seeds"]!=list(SEEDS) or run["cost_model_sha256"]!=model_hash:
        raise ValueError("Registered seeds or cost model differ from this run")
    sources={uid:["uniform"]}
    searches=[]
    for rank, seed in enumerate(SEEDS):
        r=read(OUT/f"search{rank}/architecture.json")
        if (r["objective"]!=VERSION or r["cost_model_sha256"]!=model_hash
                or r["seed"]!=seed or r["updates"]!=run["updates"]):
            raise ValueError(f"Search {rank} differs from the registered objective, seed or updates")
        if r["id"]!=route_id(r["actions"]):
            raise ValueError(f"Invalid discrete architecture ID for search {rank}")
        sources.setdefault(r["id"],[]).append(f"search{rank}")
        searches.append(r)
    baseline=Path("results/all_approx/controls/native5/validation.npz")
    with np.load(baseline,allow_pickle=False) as b:
        paired={k:b[k] for k in ("reference_indices","labels","seed","timesteps","previous_timesteps")}
    baseline_q=read(baseline.with_suffix(".metrics.json"))
    with (PREVIOUS/"comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        fssdm=next(r for r in csv.DictReader(f) if r["id"]=="FSSDM")
    models={}; valrows=[]
    for key,tags in sources.items():
        folder=OUT/"refits"/key; m=read(folder/"candidate.json"); metrics=read(folder/"validation.metrics.json")
        if (m["id"]!=route_id(m["actions"]) or key!=m["id"] or m["policy_steps"]!=policy_steps(m["actions"],pairs)
                or m["checkpoint_sha256"]!=sha(m["checkpoint"]) or metrics["n"]!=2000 or m["updates"]!=600):
            raise ValueError("Validation model mismatch: "+key)
        with np.load(folder/"validation.npz",allow_pickle=False) as b:
            if any(not np.array_equal(v,b[k]) for k,v in paired.items()): raise ValueError("Unpaired validation images")
        estimate=cost.discrete(m["actions"],pairs)
        t,k,c=estimate["offline_s"],estimate["key_B"],estimate["comm_B"]
        within_uniform=(t<=cost.anchor[0] and k<=cost.anchor[1])
        passes=(metrics["fid_std"]<baseline_q["fid_std"] and metrics["kid"]<baseline_q["kid"] and
                metrics["class_acc"]>baseline_q["class_acc"] and t<float(fssdm["offline_s"]) and k<int(fssdm["key_B"]))
        models[key]=dict(id=key,sources=tags,actions=m["actions"],checkpoint_sha256=m["checkpoint_sha256"],
               images_sha256=sha(folder/"validation.npz"),metrics=metrics,estimated_offline_s=t,estimated_key_B=k,
               estimated_comm_B=c,within_uniform_budgets_estimate=bool(within_uniform),eligible_vs_released_estimate=passes)
        valrows.append(dict(id=key,source=",".join(tags),FID=metrics["fid_std"],KID=metrics["kid"],
                            accuracy=metrics["class_acc"],estimated_offline_s=t,estimated_key_B=k,estimated_comm_B=c,
                            within_uniform_budgets_estimate=bool(within_uniform)))
    learned=[r for r in models.values() if any(s.startswith("search") for s in r["sources"])]
    selected=min(learned,key=lambda r:(not r["eligible_vs_released_estimate"],not r["within_uniform_budgets_estimate"],
                                       r["metrics"]["fid_std"],r["id"]))
    per_seed=[]
    for search in searches:
        model=models[search["id"]]
        q=model["metrics"]
        per_seed.append(dict(seed=search["seed"], source=search["source"], id=model["id"], updates=search["updates"],
            FID=q["fid_std"], KID=q["kid"], accuracy=q["class_acc"],
            delta_FID_vs_uniform=q["fid_std"]-models[uid]["metrics"]["fid_std"],
            estimated_offline_s=model["estimated_offline_s"], estimated_key_B=model["estimated_key_B"],
            within_uniform_budgets_estimate=model["within_uniform_budgets_estimate"],
            selected_architecture=(model["id"]==selected["id"])))
    table(OUT/"searches.csv",per_seed)
    for key in {selected["id"],uid}: export_checkpoint(read(OUT/"refits"/key/"candidate.json"))
    choices=codes(selected["actions"],pairs); baseline_codes=codes(ref,pairs)
    source=next(s for s in selected["sources"] if s.startswith("search"))
    with np.load(OUT/source/"gates.npz") as g: prob=g["probabilities"]
    routes=[]
    for i,(site,family,variants) in enumerate(options()):
        row=dict(site=site,family=family,uniform=variants[baseline_codes[0,i]])
        for step,t in enumerate(TIMES):
            row[f"t{t}"]=variants[choices[step,i]]
            row[f"p{t}"]=float(prob[step,i,choices[step,i]])
        routes.append(row)
    table(OUT/"selected-routes.csv",routes)
    table(OUT/"validation.csv",valrows)
    save(OUT/"freeze.json",dict(created=now(),models=models,selected=selected["id"],uniform=uid,objective=VERSION,
         cost_model_sha256=model_hash,within_uniform_budgets_estimate=selected["within_uniform_budgets_estimate"],
         selected_source=source,search_seeds=list(SEEDS),
         gate_files_sha256={f"search{i}":sha(OUT/f"search{i}/gates.npz") for i in range(len(SEEDS))},
         passes_validation_and_estimated_cost_vs_released=selected["eligible_vs_released_estimate"],
         time_varying_sites=int(np.any(choices!=choices[:1],axis=0).sum()),
         changed_slots_vs_uniform=int((choices!=baseline_codes).sum()),test_access=False))


def measurement(r):
    folder=CIPHER/r["path"]
    meta=read(folder/"matched.json")
    if (r["actual_steps"]!=5 or r["timesteps"]!=list(TIMES) or sha(folder/"site-policy-steps.txt")!=meta["site_policy_sha256"]
            or r["status"]!="complete"): raise ValueError("Incomplete full request")
    calls=[endpoint_calls(folder/(role+".log")) for role in ("server","client")]
    if calls[0]!=calls[1]: raise ValueError("Endpoint counts differ")
    if not r["variant"].startswith(VARIANT_PREFIX): raise ValueError("Wrong SHARK experiment variant")
    return dict(id=r["variant"][len(VARIANT_PREFIX):],rep=r["rep"],input_sha256=r["input_sha256"],class_label=r["class_label"],
         offline_s=r["offline_s"],key_B=r["key_server_B"]+r["key_client_B"],comm_B=r["comm_B"],
         online_s=r["latency_ms"]/1000,protocol_s=r["protocol_ms"]/1000,endpoint_calls=calls[0],
         checkpoint_sha256=r["checkpoint_sha256"],route_file_sha256=meta["site_policy_sha256"],receipt=r["path"])


def secure():
    sys.path.insert(0,str(Path("tools/cipher").resolve()))
    from run_case import run, RESULTS
    if RESULTS!=CIPHER.resolve(): raise ValueError("Wrong results directory for SHARK")
    lock=read(OUT/"freeze.json"); names=list(dict.fromkeys((lock["selected"],lock["uniform"])))
    budget=len(names)*3; finished={}
    for rep in range(3):
        for key in names if rep%2==0 else reversed(names):
            save(OUT/"secure-progress.json",dict(phase="measuring",id=key,rep=rep,completed=len(finished),total=budget,updated=now()))
            result=run(("matched",VARIANT_PREFIX+key,28,28,1,1,5,rep),TAG,42639)
            if result["status"]!="complete": raise RuntimeError((key,result.get("error")))
            row=measurement(result)
            if row["checkpoint_sha256"]!=lock["models"][key]["checkpoint_sha256"]: raise ValueError("Hash mismatch")
            finished[key,rep]=row
            table(OUT/"secure-runs.csv",list(finished.values()))
            print("complete",key,rep,row["offline_s"],row["online_s"],flush=True)
    for rep in range(3):
        if len({(finished[k,rep]["input_sha256"],finished[k,rep]["class_label"]) for k in names})!=1:
            raise ValueError("Unpaired end-to-end runs")
    rows=[]
    for key in names:
        m=lock["models"][key]; q=m["metrics"]
        rows.append(dict(id=key,role="selected" if key==names[0] else "uniform",
          FID=q["fid_std"],KID=q["kid"],accuracy=q["class_acc"],
          **{f:median(finished[key,r][f] for r in range(3)) for f in
             ("offline_s","key_B","comm_B","online_s","protocol_s","endpoint_calls")}))
    with (PREVIOUS/"comparison.csv").open(encoding="utf-8-sig",newline="") as f:
        old=next(x for x in csv.DictReader(f) if x["id"]=="FSSDM")
    released={k:(int(old[k]) if k in ("key_B","comm_B","endpoint_calls") else float(old[k])) for k in rows[0] if k not in ("id","role")}
    student=rows[0]; uniform=next(r for r in rows if r["id"]==lock["uniform"])
    if sha(MODEL_FILE) != lock["cost_model_sha256"]:
        raise ValueError("The frozen search budget changed before measurement")
    search_budget=read(MODEL_FILE)["anchor"]
    compare=lambda other:(student["FID"]<=other["FID"] and student["KID"]<=other["KID"] and student["accuracy"]>=other["accuracy"]
        and student["key_B"]<=other["key_B"] and student["offline_s"]<=other["offline_s"])
    table(OUT/"comparison.csv",[*rows,dict(id="FSSDM",role="historical released",**released)])
    save(OUT/"secure-progress.json",dict(phase="complete",completed=budget,total=budget,updated=now()))
    save(OUT/"results.json",dict(completed=now(),selected=lock["selected"],uniform=lock["uniform"],objective=VERSION,
         cost_model_sha256=lock["cost_model_sha256"],
         meets_fixed_search_offline_budgets=(student["key_B"]<=search_budget["key_B"] and student["offline_s"]<=search_budget["offline_s"]),
         meets_measured_uniform_offline_budgets=(student["key_B"]<=uniform["key_B"] and student["offline_s"]<=uniform["offline_s"]),
         time_varying_sites=lock["time_varying_sites"],changed_slots_vs_uniform=lock["changed_slots_vs_uniform"],
         distinct_and_meets_uniform=(student["id"]!=uniform["id"] and compare(uniform)),
         meets_historical_fssdm=compare(released),results=rows,historical_fssdm=released,completed_requests=budget,test_access=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["freeze","secure"]);arg=p.parse_args()
    if arg.task=="freeze": freeze()
    else: secure()
