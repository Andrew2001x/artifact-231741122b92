"""Freeze validation decisions before accessing official test data."""

import hashlib
import json
from pathlib import Path

import numpy as np
from flax.traverse_util import unflatten_dict

from .io import mnist,read,save,sha
from .layer import expand
from .search import Sampler,encode_policy,cost
from .selection import pareto,ideal


def policy_hash(schedule):
    return hashlib.sha256(np.stack([encode_policy(p) for p in schedule]).tobytes()).hexdigest()


def ablation_plan(cfg):
    root=Path(cfg["run_dir"]); arch=read(root/"architecture"/"validated.json")
    p5=read(root/"P5"/"stage_status.json")
    chosen=p5["selected"] or min(arch,key=lambda a:(a["fid_std"],a["name"]))
    p4=read(root/"layer_schedule.json")
    layers=read(root/"layer"/"validation_results.json")
    p3=read(root/"P3"/"stage_status.json")["selected"]
    palette=read(root/"layer"/"palette.json")
    def sched(r): return expand(r["grid"],palette,cfg["steps"])
    control={**p3,"grid":[[0,0,0,0]],"K":1,"feasible":True}
    guided=[r for r in layers if r["strategy"]=="guided"]
    static=min([control]+[r for r in guided if r["K"]==1 and r["feasible"]],key=lambda r:(r["cost"],r["fid_std"]))
    dynamic=[r for r in guided if len({encode_policy(p).tobytes() for p in sched(r)})>1]
    if not dynamic:
        # Explicit ablation intervention retained from the fixed-budget pilot set.
        for r in read(root/"layer"/"shortlist.json"):
            if r["strategy"]=="guided" and len({encode_policy(p).tobytes() for p in sched(r)})>1:
                dynamic.append({**r,**read(root/"layer"/r["name"]/"pilot.metrics.json"),"feasible":False})
    time=min(dynamic,key=lambda r:(not r["feasible"],r["fid_std"],r["cost"])) if dynamic else None
    jobs=[]
    for role,r in (("architecture_static",static),("architecture_timestep",time)):
        if r is None: continue
        ps=sched(r); same=policy_hash(ps)==policy_hash(p4["schedule"])
        jobs.append({"name":role,"architecture":chosen,"schedule":ps,"schedule_candidate":r["name"],
                     "reuses_trained_main":same,"root":str(root/"architecture"/chosen["name"] if same else root/"arch_ablation"/role)})
    save(root/"arch_ablation"/"plan.json",jobs)
    print("ablation jobs",[(r["name"],r["reuses_trained_main"]) for r in jobs],flush=True)


def freeze(cfg):
    root=Path(cfg["run_dir"]); target=root/"frozen_manifest.json"
    if target.exists(): return read(target)
    p3=read(root/"P3"/"stage_status.json")["selected"]
    p4=read(root/"layer_schedule.json")
    arch=read(root/"architecture"/"validated.json"); layers=read(root/"layer"/"validation_results.json")
    pfront=read(root/"global_pareto.json"); palette=p4["palette"]
    def pack(row,sch,source=None):
        return {"name":row["name"],"schedule":sch,"width":32 if source is None else source["width"],
                "depth":2 if source is None else source["depth"],"drop":[] if source is None else source["drop"],
                "checkpoint":str(Path(cfg["asset_dir"])/"teacher.msgpack") if source is None else source["checkpoint"],
                "checkpoint_sha256":cfg["release_sha256"] if source is None else source["checkpoint_sha256"],
                "fid_std":row["fid_std"],"class_acc":row["class_acc"],"cost":row["cost"],"counts":row["counts"]}
    pool=[pack(r,[r["policy"]]*cfg["steps"]) for r in pfront]
    control=pack(p3,[p3["policy"]]*cfg["steps"])
    pool.append(control)
    layer_models=[(r,pack(r,expand(r["grid"],palette,cfg["steps"]))) for r in layers if r["strategy"]=="guided"]
    pool.extend(model for _,model in layer_models)
    pool.extend(pack(r,p4["schedule"],r) for r in arch)
    budget=max(r["cost"] for r in pfront)
    ok=lambda r:r["fid_std"]<=p3["fid_std"]+cfg["max_fid_increase"] and r["class_acc"]>=p3["class_acc"]-cfg["max_accuracy_drop"]
    front=pareto([r for r in pool if ok(r)])
    roles={"ours_low_cost":front[0],"ours_balanced":ideal(front),
           "ours_high_quality":min([r for r in pool if r["cost"]<=budget],key=lambda r:(r["fid_std"],r["cost"])),
           "new_ops_static_control":control}
    for key,group in (("new_ops_layer",[m for r,m in layer_models if r["K"]==1]),
                      ("new_ops_layer_time",[m for r,m in layer_models if r["K"]>1 and len({encode_policy(p).tobytes() for p in m["schedule"]})>1])):
        if group: roles[key]=min(group,key=lambda r:(not ok(r),r["cost"],r["fid_std"]))
    for job in read(root/"arch_ablation"/"plan.json"):
        d=Path(job["root"]); r=job["architecture"]
        v=read(d/"validation.metrics.json")
        prof=read(root/"architecture"/r["name"]/"profile.json")["operator_instances"]
        c,_=cost(cfg,{"events":prof},job["schedule"])
        new={**r,"name":job["name"],**v,"cost":sum(c.values()),"counts":c,"checkpoint":str(d/"adapted.npz"),
             "checkpoint_sha256":sha(d/"adapted.npz")}
        roles[job["name"]]=pack(new,job["schedule"],new)
    unique={}; mapping={}
    for role,r in roles.items():
        if sha(r["checkpoint"])!=r["checkpoint_sha256"]: raise ValueError("changed checkpoint")
        key=hashlib.sha256((r["checkpoint_sha256"]+policy_hash(r["schedule"])).encode()).hexdigest()[:16]
        mapping[role]=key
        unique.setdefault(key,r)
    manifest={"kind":"validation_frozen_before_test","models":unique,"roles":mapping,"final_seeds":cfg["final_seeds"],
              "final_n":cfg["final_n"],"steps":cfg["steps"],"selection_rules":sha("secure_diff_nas/configs/later_selection.json"),
              "p3_sha256":sha(root/"P3"/"stage_status.json"),"p4_sha256":sha(root/"layer_schedule.json"),
              "p5_sha256":sha(root/"P5"/"stage_status.json"),"coeff_sha256":sha(root/"operator_coefficients.json"),
              "absent_roles":[k for k in ("new_ops_layer_time","architecture_timestep") if k not in mapping]}
    save(target,manifest)
    print("frozen",len(unique),"models",mapping,flush=True)
    return manifest


TEST_FILES={"t10k-images-idx3-ubyte.gz":"9fb629c4189551a2d022fa330f9573f3",
            "t10k-labels-idx1-ubyte.gz":"ec29112dd5afa0611ce80d1b7f02629c"}


def acquire_test(cfg):
    import requests, os
    root=Path(cfg["run_dir"]); frozen=read(root/"frozen_manifest.json")
    if frozen["kind"]!="validation_frozen_before_test": raise ValueError("a frozen manifest is required")
    assets=Path(cfg["asset_dir"])
    for name,md5 in TEST_FILES.items():
        dest=assets/name
        if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest()==md5: continue
        payload=None
        for u in ("https://storage.googleapis.com/cvdf-datasets/mnist/","https://ossci-datasets.s3.amazonaws.com/mnist/"):
            try:
                resp=requests.get(u+name,timeout=(5,15));resp.raise_for_status()
                if hashlib.md5(resp.content).hexdigest()==md5: payload=resp.content;break
            except requests.RequestException: pass
        cache=os.environ.get("FDM_MNIST_CACHE")
        if payload is None and cache:
            for p in Path(cache).rglob(name):
                if not p.is_file(): continue
                data=p.read_bytes()
                if hashlib.md5(data).hexdigest()==md5: payload=data;break
        if payload is None: raise FileNotFoundError(name+" unavailable from verified MNIST sources")
        dest.write_bytes(payload)
    save(root/"test_access.json",{"manifest_sha256":sha(root/"frozen_manifest.json"),
         "files":{n:sha(assets/n) for n in TEST_FILES}})


def load_sampler(cfg,r):
    if r["checkpoint_sha256"]==cfg["release_sha256"]: return Sampler(cfg)
    if sha(r["checkpoint"])!=r["checkpoint_sha256"]: raise ValueError("adapted weights changed")
    with np.load(r["checkpoint"]) as stored:
        weights=unflatten_dict({tuple(k.split("/")):stored[k] for k in stored.files})
    return Sampler(cfg,drop=r["drop"],overrides={"base_channels":r["width"],"num_res_blocks":r["depth"]},weights=weights)


def generate(cfg,shard,workers):
    from .layer import trajectory
    root=Path(cfg["run_dir"]); mf=read(root/"frozen_manifest.json")
    if read(root/"test_access.json")["manifest_sha256"]!=sha(root/"frozen_manifest.json"): raise ValueError("manifest changed")
    _,labels=mnist(cfg["asset_dir"],"test")
    if len(labels)!=mf["final_n"]: raise ValueError("expected complete official test split")
    ids=np.arange(len(labels),dtype=np.int32)
    for j,(key,row) in enumerate(mf["models"].items()):
        s=None
        for i,seed in enumerate(mf["final_seeds"]):
            if (j*len(mf["final_seeds"])+i)%workers!=shard: continue
            out=root/"final"/key/f"seed{seed}.npz"
            if out.with_suffix(".run.json").exists(): continue
            if s is None: s=load_sampler(cfg,row)
            # Isolate first executable warm-up from final sampling runtime.
            warm=root/"final"/key/f"warmup-{shard}.npz"
            warm_s=s.generate(row["schedule"],ids[:cfg["batch"]],labels[:cfg["batch"]],seed,cfg["steps"],warm)
            elapsed=s.generate(row["schedule"],ids,labels,seed,cfg["steps"],out)
            refpath=root/"final"/"paired"/f"teacher{seed}.npy"
            if not refpath.exists():
                import os
                _,ref=trajectory(s,ids[:cfg["batch"]],seed,labels=labels)
                refpath.parent.mkdir(exist_ok=True,parents=True)
                tmp=refpath.with_name(f"teacher{seed}-{os.getpid()}.npy")
                np.save(tmp,ref);os.replace(tmp,refpath)
            ref=np.load(refpath); ims=np.load(out)["images"][:len(ref)]
            from scipy.ndimage import uniform_filter
            avg=lambda x:uniform_filter(x.astype(np.float64),size=(1,7,7),mode="reflect")
            ux,uy=avg(ims),avg(ref); correction=49/48
            vx=(avg(ims.astype(float)**2)-ux**2)*correction; vy=(avg(ref.astype(float)**2)-uy**2)*correction
            vxy=(avg(ims.astype(float)*ref)-ux*uy)*correction
            ss=((2*ux*uy+.01**2)*(2*vxy+.03**2))/((ux**2+uy**2+.01**2)*(vx+vy+.03**2))
            save(out.with_suffix(".run.json"),{"n":len(ids),"seed":seed,"model":key,"plain_runtime_s":elapsed,
                 "warmup_s":warm_s,"paired_n":len(ref),"mse_paired":float(np.mean((ref-ims)**2)),
                 "ssim_paired":float(ss[:,3:-3,3:-3].mean()),"manifest_sha256":sha(root/"frozen_manifest.json")})
            print("final sampled",key,seed,elapsed,flush=True)


def sweep(cfg):
    root=Path(cfg["run_dir"]); mf=read(root/"frozen_manifest.json")
    r=mf["models"][mf["roles"]["ours_balanced"]];s=load_sampler(cfg,r)
    ids=s.ids["validation"]
    for steps in cfg["step_sweep"]:
        # Preserve the relative position of each public reverse-time phase.
        sched=[r["schedule"][k*len(r["schedule"])//steps] for k in range(steps)]
        path=root/"step_sweep"/f"steps{steps}.npz"
        if not path.exists(): s.generate(sched,ids,s.labels[ids],cfg["seed"]+301,steps,path)
