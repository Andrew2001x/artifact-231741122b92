"""Post-freeze, validation-only crossed topology/routing study at fixed training budget."""
import argparse
from pathlib import Path
import numpy as np
from .architecture import train
from .cli import config
from .io import read,save,sha,table


def plan(cfg):
    root=Path(cfg["run_dir"])
    dst=root/"matched_adaptation"
    path=dst/"plan.json"
    if path.exists(): return read(path)
    mf=read(root/"frozen_manifest.json")
    arch=read(root/"architecture_registry.json")
    full=next(r for r in arch if r["name"]=="A32d2_all")
    pruned=read(root/"P5"/"stage_status.json")["selected"]
    jobs=[]
    for seed in (2342,2343,2344):
        for graph,base in (("full",full),("pruned",pruned)):
            for mode,role in (("static","architecture_static"),("scheduled","architecture_timestep")):
                candidate=mf["models"][mf["roles"][role]]
                name=f"{graph}_{mode}_{seed}"
                reuse=graph=="pruned" and seed==2342
                folder=Path(candidate["checkpoint"]).parent if reuse else dst/name
                jobs.append({"name":name,"architecture":base,"graph":graph,"routing":mode,"training_seed":seed,
                             "schedule":candidate["schedule"],"root":str(folder),"reuse":reuse})
    out={"purpose":"post-freeze diagnostic on the existing 2000 training-split validation examples; no test scoring",
         "frozen_sha256":sha(root/"frozen_manifest.json"),"steps":300,"jobs":jobs}
    save(path,out)
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["plan","run","summarize"])
    p.add_argument("--shard",type=int,default=0);p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    cfg=config(Path("secure_diff_nas/configs/mnist_search.yaml"))
    root=Path(cfg["run_dir"]); manifest=plan(cfg); jobs=manifest["jobs"]
    if manifest["frozen_sha256"]!=sha(root/"frozen_manifest.json"): raise ValueError("frozen decisions changed")
    if args.action=="run":
        fresh=[j for j in jobs if not j["reuse"]]
        for job in fresh[args.shard::args.workers]: train(cfg,0,job)
    elif args.action=="summarize":
        output=[]
        for job in jobs:
            base=Path(job["root"]);tr=read(base/"training.json");scores=read(base/"validation.metrics.json")
            if tr["seed"]!=job["training_seed"] or tr["steps"]!=300 or scores["n"]!=2000: raise ValueError(job["name"])
            output.append({**{k:job[k] for k in ("name","graph","routing","training_seed","reuse")},
                           **scores,"updates":tr["steps"],"checkpoint_sha256":tr["checkpoint_sha256"]})
        table(root/"matched_adaptation"/"results.csv",output)
        summary=[]
        for graph in ("full","pruned"):
            for mode in ("static","scheduled"):
                group=[r for r in output if r["graph"]==graph and r["routing"]==mode]
                rec={"graph":graph,"routing":mode,"training_seeds":len(group),"validation_generation_seed":343,"images":2000}
                for key in ("fid_std","kid","class_acc"):
                    x=[r[key] for r in group];rec[key+"_mean"]=np.mean(x);rec[key+"_sd"]=np.std(x,ddof=1)
                summary.append(rec)
        table(root/"matched_adaptation"/"summary.csv",summary)


if __name__=="__main__": main()
