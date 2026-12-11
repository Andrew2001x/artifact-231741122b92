"""Freeze validation candidates and summarize real five-step requests independently of test data."""
import argparse
from pathlib import Path
from statistics import median
import re
import sys
import time

from .io import read,save,sha,table
from .site_space import OUT, AUDIT, measured, policies, uniform

CIPHER=OUT/"cipher"
FSSDM="FSSDM"
FIELDS=("offline_s","key_B","comm_B","online_s","protocol_s","endpoint_calls")


def freeze():
    import numpy as np
    sys.path.insert(0,str(Path("tools/cipher").resolve()))
    from freeze_all_approx import export_checkpoint
    pairs=read(OUT/"space.json")["pairs"]; costs=read(OUT/"cost-table.json"); sites=read(AUDIT)["sites"]
    baseline=read("results/all_approx/secure_summary.json")["AllApprox5"]
    ref=measured(uniform("uniform",pairs),pairs,costs,sites)
    items=[]
    site_choices=[]
    uniform_sites=policies(uniform("uniform",pairs),pairs)
    reference_dir=Path("results/all_approx/controls/native5")
    with np.load(reference_dir/"validation.npz",allow_pickle=False) as data:
        paired={k:data[k] for k in ("reference_indices","labels","seed","timesteps","previous_timesteps")}
    reference_metrics=read(reference_dir/"validation.metrics.json")
    if reference_metrics["n"]!=len(paired["labels"]) or len(paired["labels"])!=2000:
        raise ValueError("Incomplete published FSSDM validation output")
    for entry in read(OUT/"roster.json"):
        folder=OUT/"refits"/entry["id"]; meta=read(folder/"candidate.json")
        metrics=read(folder/"validation.metrics.json")
        if metrics["n"]!=2000 or meta["action"]!=entry["action"] or sha(meta["checkpoint"])!=meta["checkpoint_sha256"]:
            raise ValueError("Incomplete or mismatching finalist")
        if meta["policy"]!=policies(entry["action"],pairs): raise ValueError("Stored site choices differ for "+entry["id"])
        if any(source.startswith("NAS") for source in entry["sources"]):
            for site,choices in sorted(meta["policy"].items()):
                for family,choice in choices.items():
                    site_choices.append(dict(id=entry["id"],source=",".join(entry["sources"]),site=site,
                         family=family,choice=choice,uniform_choice=uniform_sites[site][family]))
        with np.load(folder/"validation.npz",allow_pickle=False) as data:
            if any(not np.array_equal(data[k],value) for k,value in paired.items()):
                raise ValueError("Validation inputs differ for "+entry["id"])
        export_checkpoint(meta)
        k,c=measured(entry["action"],pairs,costs,sites)-ref
        items.append(dict(**entry,checkpoint_sha256=meta["checkpoint_sha256"],metrics=metrics,
                          estimated_key_B=baseline["keys_GiB"]*2**30+k,
                          estimated_comm_B=baseline["traffic_MiB"]*2**20+c,
                          images_sha256=sha(folder/"validation.npz")))
    items.sort(key=lambda x:(x["metrics"]["fid_std"],x["id"]))
    table(OUT/"finalist-sites.csv",site_choices)
    table(OUT/"validation-comparison.csv",[dict(id=FSSDM,sources="released FSSDM",FID=reference_metrics["fid_std"],
          KID=reference_metrics["kid"],accuracy=reference_metrics["class_acc"],n=reference_metrics["n"])]+[
          dict(id=x["id"],sources=",".join(x["sources"]),FID=x["metrics"]["fid_std"],KID=x["metrics"]["kid"],
               accuracy=x["metrics"]["class_acc"],n=x["metrics"]["n"],estimated_offline_key_B=x["estimated_key_B"],
               estimated_online_comm_B=x["estimated_comm_B"]) for x in items])
    save(OUT/"validation-freeze.json",dict(candidates=items,created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         split="validation",test_access=False,quality="FID, KID and requested-class accuracy",released_fssdm=reference_metrics,
         rule="Among NAS or palette candidates matching or improving refitted uniform FID, KID, accuracy, offline key bytes and online traffic, with lower keys and traffic than FSSDM, minimize FID. Always report all measurements and the best-FID candidate separately."))


def endpoint_calls(path):
    totals=[line.split(",") for line in path.read_text(errors="replace").splitlines()
            if line.startswith("[PROFILE_TIMER_TABLE] network_total,")]
    if len(totals)!=1 or len(totals[0])!=4:
        raise ValueError(f"Missing SHARK endpoint count in {path}")
    return int(totals[0][3])


def request_row(receipt):
    r=read(receipt); folder=CIPHER/r["path"]
    if r["actual_steps"]!=5 or r["status"]!="complete": raise ValueError(receipt)
    counts=[endpoint_calls(folder/(role+".log")) for role in ("server","client")]
    if counts[0]!=counts[1]: raise ValueError(("unequal endpoint calls",counts))
    return dict(name=r["variant"],rep=r["rep"],input_sha256=r["input_sha256"],class_label=r["class_label"],
                offline_s=r["offline_s"],key_B=r["key_server_B"]+r["key_client_B"],comm_B=r["comm_B"],
                online_s=r["latency_ms"]/1000,protocol_s=r["protocol_ms"]/1000,endpoint_calls=counts[0],
                receipt=str(receipt))


def measure():
    sys.path.insert(0,str(Path("tools/cipher").resolve()))
    from run_case import run
    locked=read(OUT/"validation-freeze.json")
    names=[FSSDM]+["SiteNAS-"+r["id"] for r in locked["candidates"]]
    finished={(r["name"],r["rep"]):r for r in (request_row(f) for f in (CIPHER/"runs").glob("matched-*-site-denoiser-v1/complete.json"))}
    for rep in range(3):
        order=names[rep:]+names[:rep]
        if rep%2: order.reverse()
        for name in order:
            complete=None
            for attempt in range(2):
                complete=run(("matched",name,28,28,1,1,5,rep),"site-denoiser-v1",42339)
                if complete["status"]=="complete": break
            if complete["status"]!="complete": raise RuntimeError((name,complete.get("error")))
            finished[name,rep]=request_row(CIPHER/Path(complete["path"]).parent/"complete.json")
            table(OUT/"secure-runs-progress.csv",sorted(finished.values(),key=lambda r:(r["rep"],r["name"])))
            save(OUT/"secure-progress.json",{"last":name,"repeat":rep,
                 "completed":len(finished),"expected":3*len(names)})


def summarize():
    frozen=read(OUT/"validation-freeze.json")
    locked=frozen["candidates"]
    rows=[request_row(f) for f in sorted((CIPHER/"runs").glob("matched-*-site-denoiser-v1/complete.json"))]
    for rep in range(3):
        rr=[r for r in rows if r["rep"]==rep]
        if len(rr)!=1+len(locked) or len({(r["input_sha256"],r["class_label"]) for r in rr})!=1:
            raise ValueError("Incomplete or unpaired full requests")
    table(OUT/"secure-runs.csv",rows)
    costs={}
    for name in sorted({r["name"] for r in rows}):
        subset=[r for r in rows if r["name"]==name]
        if len(subset)!=3: raise ValueError(name)
        costs[name]={f:median(r[f] for r in subset) for f in FIELDS if subset[0][f] is not None}
    baseline=next(r for r in locked if "uniform" in r["sources"])
    ub=costs["SiteNAS-"+baseline["id"]]; fb=costs[FSSDM]; bm=baseline["metrics"]
    published=frozen["released_fssdm"]
    result=[]; eligible=[]
    for row in locked:
        q=row["metrics"]; k=costs["SiteNAS-"+row["id"]]
        good=(row["id"]!=baseline["id"] and q["fid_std"]<=bm["fid_std"] and q["kid"]<=bm["kid"]
              and q["class_acc"]>=bm["class_acc"] and k["key_B"]<=ub["key_B"] and k["comm_B"]<=ub["comm_B"]
              and k["key_B"]<fb["key_B"] and k["comm_B"]<fb["comm_B"])
        if good: eligible.append(row)
        result.append(dict(id=row["id"],sources=",".join(row["sources"]),FID=q["fid_std"],KID=q["kid"],
                           accuracy=q["class_acc"],**k,eligible=good,
                           better_quality_vs_released=(q["fid_std"]<published["fid_std"] and q["kid"]<published["kid"]
                                                       and q["class_acc"]>published["class_acc"]),
                           lower_bytes_vs_released=k["key_B"]<fb["key_B"] and k["comm_B"]<fb["comm_B"],
                           faster_vs_released=k["offline_s"]<fb["offline_s"] and k["online_s"]<fb["online_s"]))
    table(OUT/"selection.csv",result)
    table(OUT/"comparison.csv",[dict(id=FSSDM,sources="released FSSDM",FID=published["fid_std"],
          KID=published["kid"],accuracy=published["class_acc"],**fb)]+result)
    is_new=lambda r:any(source.startswith("NAS") for source in r["sources"])
    save(OUT/"selection.json",dict(winner=eligible[0]["id"] if eligible else None,
         new_winner=next((r["id"] for r in eligible if is_new(r)),None),
         best_new_validation_FID=next(r["id"] for r in locked if is_new(r)),
         best_validation_FID=locked[0]["id"],uniform_control=baseline["id"],full_costs=costs,
         results=result,test_access=False,completed=time.strftime("%Y-%m-%dT%H:%M:%S%z")))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("action",choices=["freeze","measure","summarize"])
    {"freeze":freeze,"measure":measure,"summarize":summarize}[p.parse_args().action]()
