import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .io import read,save,table,sha
from .model import STAGES,noise,schedule
from .search import Sampler,cost,encode_policy
from .selection import ideal,pareto


def expand(grid,palette,steps):
    return [{stage:palette[int(grid[min(k*len(grid)//steps,len(grid)-1)][j])]
             for j,stage in enumerate(STAGES)} for k in range(steps)]


def palette_for(cfg):
    root=Path(cfg["run_dir"])
    reps=read(root/"global_best_by_budget.json")
    front=read(root/"global_pilot_pareto.json")
    palette=[]
    for r in [reps["balanced"],reps["low_cost"],reps["high_quality"],*front]:
        p=r["policy"]["*"]
        if p not in palette: palette.append(p)
        if len(palette)==4: break
    if len(palette)<2:
        from .search import global_policies
        palette.extend(p for p in global_policies(root) if p not in palette)
    return palette[:4]


def trajectory(s,ids,seed,labels=None):
    cfg=s.cfg
    times,prevs=schedule(cfg["steps"])
    x=noise(seed,ids)
    y=jnp.asarray((s.labels if labels is None else labels)[ids],dtype=jnp.int32)
    hist=[]
    for t,prev in zip(times,prevs):
        ti=jnp.full((len(ids),),t,jnp.int32)
        e=s.teacher({"params":s.backbone.weights},x,ti,y)
        a=s.backbone.alpha[t]; ap=s.backbone.alpha[prev]
        xf=jnp.sqrt(ap)*jnp.clip((x-jnp.sqrt(1-a)*e)/jnp.sqrt(a),-1,1)+jnp.sqrt(1-ap)*e
        hist.append((x,ti,y,e,xf,a,ap))
        x=xf
    return hist,(np.asarray(x[...,0])+1).clip(0,2)/2


def proxy(s,hist,sched,cache):
    eps,step=[],[]
    for i,(h,p) in enumerate(zip(hist,sched)):
        code=encode_policy(p)
        key=(i,code.tobytes())
        if key not in cache:
            x,t,y,e,ref,a,ap=h
            out=s.predict(s.weights,x,t,y,code)
            update=jnp.sqrt(ap)*jnp.clip((x-jnp.sqrt(1-a)*out)/jnp.sqrt(a),-1,1)+jnp.sqrt(1-ap)*out
            cache[key]=(float(jnp.mean((out-e)**2)),float(jnp.mean((update-ref)**2)))
        a,b=cache[key];eps.append(a);step.append(b)
    return np.asarray(eps),np.asarray(step)


def row_for(cfg,prof,palette,grid,name,s,hist,cache):
    sched=expand(grid,palette,cfg["steps"])
    e,d=proxy(s,hist,sched,cache)
    counts,ref=cost(cfg,prof,sched)
    return {"name":name,"grid":np.asarray(grid).tolist(),"K":len(grid),"eps_teacher_mse":float(e.mean()),
            "step_mse":float(d.mean()),"cost":sum(counts.values()),"counts":counts,"reference_counts":ref}


def search(cfg):
    root=Path(cfg["run_dir"]); folder=root/"layer"
    if read(root/"P3"/"stage_status.json")["status"]!="complete": raise ValueError("P3 control required")
    prof=read(root/"profile.json"); palette=palette_for(cfg); save(folder/"palette.json",palette)
    s=Sampler(cfg); ids=s.ids["calibration"][:cfg["smoke"]]; seed=cfg["seed"]+401
    hist,teacher_end=trajectory(s,ids,seed)
    save(folder/"calibration_trajectory.json",{"sample_ids":ids.tolist(),"seed":seed,"timesteps":schedule(cfg["steps"])[0].tolist()})
    cache={}; sens_layers=[]; sens_times=[]
    # Use the lowest-count alternative to the control, measured on the actual shapes.
    alt=min(range(1,len(palette)),key=lambda z:sum(cost(cfg,prof,[{"*":palette[z]}])[0].values()))
    base=np.zeros((1,len(STAGES)),dtype=int)
    base_end=folder/"sensitivity"/"control.npz"
    if not base_end.exists(): s.generate(expand(base,palette,cfg["steps"]),ids,s.labels[ids],seed,cfg["steps"],base_end)
    cb=np.load(base_end)["images"]
    base_eps,_=proxy(s,hist,expand(base,palette,cfg["steps"]),cache)
    sensitivities={}
    for mode,groups in (("layer",4),("time",4)):
        for j in range(groups):
            grid=np.zeros((4 if mode=="time" else 1,len(STAGES)),dtype=int)
            if mode=="time": grid[j,:]=alt
            else: grid[:,j]=alt
            sched=expand(grid,palette,cfg["steps"])
            e,d=proxy(s,hist,sched,cache)
            dest=folder/"sensitivity"/f"{mode}{j}.npz"
            if not dest.exists(): s.generate(sched,ids,s.labels[ids],seed,cfg["steps"],dest)
            ims=np.load(dest)["images"]
            subset=np.arange(cfg["steps"])*4//cfg["steps"]==j if mode=="time" else np.ones(cfg["steps"],bool)
            r=dict(group=STAGES[j] if mode=="layer" else j,times=schedule(cfg["steps"])[0][subset].tolist(),
                   eps_teacher_mse=float(e[subset].mean()),eps_change=float((e-base_eps)[subset].mean()),
                   step_mse=float(d[subset].mean()),endpoint_mse_teacher=float(np.mean((ims-teacher_end)**2)),
                   endpoint_mse_control=float(np.mean((ims-cb)**2)))
            (sens_layers if mode=="layer" else sens_times).append(r)
            sensitivities[mode,j]=r["endpoint_mse_control"]
    table(root/"layer_sensitivity.csv",sens_layers); table(root/"timestep_sensitivity.csv",sens_times)
    rng=np.random.default_rng(cfg["seed"]); evaluated=[]; selected=[]
    per=cfg["layer_budget"]//3
    for k in (1,2,4):
        shape=(k,len(STAGES))
        for strategy in ("guided","random"):
            seen=set(); pool=[np.zeros(shape,dtype=int)]; rows=[]; launched=0
            while len(rows)<per:
                if strategy=="random":
                    grid=rng.integers(0,len(palette),size=shape)
                else:
                    if not pool: raise RuntimeError("empty search beam")
                    grid=pool.pop(0)
                ident=grid.tobytes()
                if ident in seen: continue
                seen.add(ident)
                name=f"L{k}{strategy[0]}{len(rows):02d}"
                row=row_for(cfg,prof,palette,grid,name,s,hist,cache)
                row["strategy"]=strategy; rows.append(row)
                if strategy=="guided":
                    neighbors=[]
                    for ti,st in itertools.product(range(k),range(len(STAGES))):
                        for val in range(len(palette)):
                            if val==grid[ti,st]: continue
                            new=grid.copy(); new[ti,st]=val
                            if new.tobytes() in seen: continue
                            # Prioritize inexpensive changes in low-sensitivity groups.
                            sc=sum(cost(cfg,prof,expand(new,palette,1))[0].values()) if k==1 else sum(
                                cost(cfg,prof,[expand(new,palette,k)[ti]])[0].values())
                            local=sensitivities["layer",st]+sensitivities["time",min(3,4*ti//k)]
                            neighbors.append((sc,local,new))
                    neighbors.sort(key=lambda z:(z[0],z[1],z[2].tobytes()))
                    # Extend the strongest measured incumbent first at alternating depths.
                    new_pool=[z[2] for z in neighbors[:max(3,per//2)]]
                    if row["eps_teacher_mse"]<=np.median([v["eps_teacher_mse"] for v in rows]): pool=new_pool+pool
                    else: pool.extend(new_pool)
            evaluated.extend(rows)
            proxyrows=[{**r,"fid_std":r["eps_teacher_mse"]} for r in rows]
            pf=pareto(proxyrows)
            for v in (ideal(pf),min(proxyrows,key=lambda r:(r["eps_teacher_mse"],r["name"]))):
                match=next(row for row in rows if row["name"]==v["name"])
                if match not in selected: selected.append(match)
    with (root/"layer_search_history.jsonl").open("w") as f:
        for r in evaluated: f.write(json.dumps(r)+"\n")
    save(folder/"shortlist.json",selected)
    for row in selected:
        dest=folder/row["name"]/"pilot.npz"; idx=s.ids["pilot"]
        if not dest.exists(): s.generate(expand(row["grid"],palette,cfg["steps"]),idx,s.labels[idx],cfg["seed"]+201,cfg["steps"],dest)
    print("layer schedules",len(evaluated),"pilots",len(selected),flush=True)


def validate(cfg):
    root=Path(cfg["run_dir"]); folder=root/"layer"; palette=read(folder/"palette.json")
    s=Sampler(cfg); ids=s.ids["validation"]
    groups={}
    for row in read(folder/"shortlist.json"):
        scores=read(folder/row["name"]/"pilot.metrics.json")
        groups.setdefault((row["strategy"],row["K"]),[]).append({**row,**scores})
    selected=[ideal(pareto(rows)) for rows in groups.values()]
    save(folder/"validation_shortlist.json",selected)
    for row in selected:
        dest=folder/row["name"]/"validation.npz"
        if not dest.exists(): s.generate(expand(row["grid"],palette,cfg["steps"]),ids,s.labels[ids],cfg["seed"]+301,cfg["steps"],dest)


def freeze(cfg):
    root=Path(cfg["run_dir"]); folder=root/"layer"; control=read(root/"P3"/"stage_status.json")["selected"]
    palette=read(folder/"palette.json")
    rows=[]
    for r in read(folder/"validation_shortlist.json"):
        v={**r,**read(folder/r["name"]/"validation.metrics.json")}
        v["feasible"]=v["fid_std"]<=control["fid_std"]+cfg["max_fid_increase"] and v["class_acc"]>=control["class_acc"]-cfg["max_accuracy_drop"]
        rows.append(v)
    p3={**control,"grid":[[0,0,0,0]],"K":1,"strategy":"P3","feasible":True}
    chosen=min([p3]+[r for r in rows if r["feasible"] and r["strategy"]=="guided"],key=lambda r:(r["cost"],r["fid_std"],r["name"]))
    manifest={**chosen,"schedule":expand(chosen["grid"],palette,cfg["steps"]),"palette":palette}
    save(root/"layer_schedule.json",manifest); save(root/"layer_pareto.json",pareto([p3,*rows]))
    save(folder/"validation_results.json",rows)
    save(root/"P4"/"stage_status.json",{"stage":"P4","status":"complete","attempted_per_strategy":cfg["layer_budget"],
         "strategies":["guided","random"],"validation_count":len(rows),"input_P3_sha256":sha(root/"P3"/"stage_status.json"),
         "selected":chosen["name"],"used_P3_control":chosen["name"]==p3["name"],"next":"search-architecture"})
    print("frozen P4",chosen["name"],chosen["fid_std"],chosen["cost"],flush=True)
