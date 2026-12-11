from collections import Counter
from pathlib import Path
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict,unflatten_dict

from .io import mnist,read,save,sha,table
from .model import Backbone,Routes,noise,schedule
from .search import Sampler,cost,encode_policy
from .selection import pareto


def blocks(depth):
    keys={}
    i=0
    for stage in (0,1,2):
        for r in range(depth):
            keys[f"downs_{i}"]=("down",stage,r); i+=1
        if stage<2:
            keys[f"downs_{i}"]=("sub",stage); i+=1
    i=0
    for stage in (2,1,0):
        for r in range(depth+1):
            keys[f"ups_{i}"]=("up",stage,r); i+=1
        if stage>0:
            keys[f"ups_{i}"]=("enlarge",stage); i+=1
    return keys


def prune_sets(depth):
    b=blocks(depth)
    enc=[n for n,k in b.items() if k[:2]==("down",1)]
    dec=[n for n,k in b.items() if k[:2]==("up",1)]
    return {"all":[], "one_encoder":enc[:1], "one_decoder":dec[-1:],"encoder":enc,
            "decoder":dec,"middle":["mid_0"],"one_each":enc[:1]+dec[-1:],"high_res":enc+dec}


def init_student(bb,routes,width,depth):
    args={"base_channels":width,"num_res_blocks":depth}
    net=bb.model(routes,args)
    x=jnp.zeros((1,28,28,1)); t=jnp.array([501]); y=jnp.array([3])
    target=flatten_dict(jax.eval_shape(lambda:net.init(jax.random.PRNGKey(42),x,t,y))["params"])
    teacher=flatten_dict(bb.weights)
    names=blocks(depth); teacher_names={v:k for k,v in blocks(2).items()}
    out={}
    for path,shape in target.items():
        first=teacher_names[names[path[0]]] if path[0] in names else path[0]
        source=teacher[(first,*path[1:])]
        if source.ndim!=len(shape.shape) or any(a>b for a,b in zip(shape.shape,source.shape)):
            raise ValueError(f"unsupported transfer at {path}: {source.shape} -> {shape.shape}")
        out[path]=source[tuple(slice(0,n) for n in shape.shape)]
    return net,unflatten_dict(out)


def tensor_profile(net,weights):
    x=jnp.zeros((1,28,28,1));t=jnp.array([501]);y=jnp.array([3])
    graph=jax.make_jaxpr(lambda p,x,t,y:net.apply({"params":p},x,t,y))(weights,x,t,y).jaxpr
    tensor=[]
    for eq in graph.eqns:
        op=eq.primitive.name
        if op not in ("dot_general","conv_general_dilated"): continue
        a,b=(v.aval.shape for v in eq.invars[:2]); out=eq.outvars[0].aval.shape
        if op=="conv_general_dilated":
            dims=eq.params["dimension_numbers"]
            reduction=int(np.prod([b[dims.rhs_spec[i]] for i in range(1,len(b))]))
            op="transposed_conv" if any(v!=1 for v in eq.params["lhs_dilation"]) else "conv"
        else:
            axis=eq.params["dimension_numbers"][0][0]
            reduction=int(np.prod([a[j] for j in axis]))
        tensor.append({"operator":op,"path":str(eq.source_info.name_stack),"lhs":a,"rhs":b,"out":out,
                       "output_elements":int(np.prod(out)),"dense_dot_terms":int(np.prod(out))*reduction})
    return tensor


def enumerate_candidates(cfg):
    root=Path(cfg["run_dir"]); p4=read(root/"layer_schedule.json")["schedule"]
    bb=Backbone(cfg); specs=read(root/"operator_coefficients.json")
    rows=[]
    for width in (32,24,16):
        for depth in (2,1):
            for mask,drop in prune_sets(depth).items():
                name=f"A{width}d{depth}_{mask}"
                routes=Routes(specs,{},drop=drop)
                net,params=init_student(bb,routes,width,depth)
                tensors=tensor_profile(net,params)
                counts,ref=cost(cfg,{"events":routes.events},p4)
                meta={"name":name,"width":width,"depth":depth,"mask":mask,"drop":drop,
                      "counts":counts,"cost":sum(counts.values()),"tensor_calls":len(tensors),
                      "tensor_output_elements":sum(t["output_elements"] for t in tensors)*cfg["steps"],
                      "dense_dot_terms":sum(t["dense_dot_terms"] for t in tensors)*cfg["steps"],
                      "parameters":sum(x.size for x in jax.tree_util.tree_leaves(params)),"status":"shape_checked"}
                rows.append(meta)
                save(root/"architecture"/name/"profile.json",{"operator_instances":routes.events,"tensor_calls_per_step":tensors})
    base=next(r for r in rows if r["width"]==32 and r["depth"]==2 and r["mask"]=="all")
    # Select by three disjoint intervention types at the predeclared cost target.
    groups=[
        [r for r in rows if r["width"]==32 and r["depth"]==2 and r["mask"]!="all"],
        [r for r in rows if r["width"]<32 and r["depth"]==2],
        [r for r in rows if r["width"]==32 and r["depth"]==1]]
    selected=[min(g,key=lambda r:(abs(r["cost"]/base["cost"]-.85),r["tensor_output_elements"],r["name"])) for g in groups]
    save(root/"architecture_registry.json",rows)
    save(root/"architecture"/"train_shortlist.json",selected)
    print("architecture shapes",len(rows),[x["name"] for x in selected],flush=True)


def train(cfg,index,job=None):
    root=Path(cfg["run_dir"]); p4=read(root/"layer_schedule.json")["schedule"]
    row=read(root/"architecture"/"train_shortlist.json")[index] if job is None else job["architecture"]
    if job is None:
        dest=root/"architecture"/row["name"]
    else:
        p4=job["schedule"]; dest=Path(job["root"])
    path=dest/"adapted.npz"
    if (dest/"validation.npz").exists() and path.exists(): return
    bb=Backbone(cfg); specs=read(root/"operator_coefficients.json")
    route=Routes(specs,{},dynamic=True,drop=row["drop"])
    # Create the teacher-compatible tree before binding the dynamic public codes.
    _,weights=init_student(bb,Routes(specs,{},drop=row["drop"]),row["width"],row["depth"])
    overrides={"base_channels":row["width"],"num_res_blocks":row["depth"]}
    net=bb.model(route,overrides)
    optim=optax.adamw(2e-5,weight_decay=1e-4)
    state=optim.init(weights)
    teacher=jax.jit(bb.teacher.apply)
    @jax.jit
    def update(p,st,x,t,y,eps,teach,codes):
        def objective(params):
            route.codes=codes
            try: pred=net.apply({"params":params},x,t,y)
            finally: route.codes=None
            return .5*jnp.mean((pred-eps)**2)+.5*jnp.mean((pred-teach)**2)
        loss,grad=jax.value_and_grad(objective)(p)
        updates,new=optim.update(grad,st,p)
        return optax.apply_updates(p,updates),new,loss
    raw,labels=mnist(cfg["asset_dir"])
    with np.load(root/"split_indices.npz") as splits:
        train_ids=splits["classifier_train"]; val=splits["validation"]; cal=splits["calibration"][:cfg["smoke"]]
    times=schedule(cfg["steps"])[0]; train_seed=(job or {}).get("training_seed",2342)
    rng=np.random.default_rng(train_seed)
    B=cfg["batch"]
    sampler=Sampler(cfg,drop=row["drop"],overrides=overrides,weights=weights)
    before=dest/"pre_adaptation.npz"
    if not before.exists(): sampler.generate(p4,cal,labels[cal],cfg["seed"]+101,cfg["steps"],before)
    logs=[]; start=time.monotonic()
    for i in range(cfg.get("distill_steps",300)):
        ids=rng.choice(train_ids,B,replace=False); slot=int(rng.integers(len(times))); ti=int(times[slot])
        e=noise(70000+i,ids); a=bb.alpha[ti]; y=jnp.asarray(labels[ids],jnp.int32)
        x=jnp.sqrt(a)*(jnp.asarray(raw[ids,...,None])/127.5-1)+jnp.sqrt(1-a)*e
        t=jnp.full((B,),ti,jnp.int32); target=teacher({"params":bb.weights},x,t,y)
        weights,state,loss=update(weights,state,x,t,y,e,target,encode_policy(p4[slot]))
        value=float(loss)
        if not np.isfinite(value): raise FloatingPointError(f"training divergence at step {i}")
        logs.append({"step":i+1,"time":ti,"loss":value})
        if (i+1)%50==0: print(row["name"],i+1,value,flush=True)
    table(dest/"training.csv",logs)
    np.savez_compressed(path,**{"/".join(k):np.asarray(v) for k,v in flatten_dict(weights).items()})
    save(dest/"training.json",{"steps":len(logs),"batch":B,"elapsed_s":time.monotonic()-start,"checkpoint_sha256":sha(path),
         "transfer":"semantic block mapping and prefix slicing","loss":"0.5 noise MSE + 0.5 exact teacher MSE",
         "seed":train_seed,"timestep_support":times.tolist()})
    sampler.weights=weights
    sampler.generate(p4,cal,labels[cal],cfg["seed"]+101,cfg["steps"],dest/"post_adaptation.npz")
    sampler.generate(p4,val,labels[val],cfg["seed"]+301,cfg["steps"],dest/"validation.npz")
    print("validated samples",row["name"],flush=True)


def freeze(cfg):
    root=Path(cfg["run_dir"]); rows=read(root/"architecture"/"train_shortlist.json")
    p3=read(root/"P3"/"stage_status.json")["selected"]; p4=read(root/"layer_schedule.json")
    scored=[]
    for row in rows:
        d=root/"architecture"/row["name"]
        tr=read(d/"training.json"); quality=read(d/"validation.metrics.json")
        ok=quality["fid_std"]<=p3["fid_std"]+cfg["max_fid_increase"] and quality["class_acc"]>=p3["class_acc"]-cfg["max_accuracy_drop"]
        scored.append({**row,**quality,"feasible":ok,"checkpoint":str(d/"adapted.npz"),"checkpoint_sha256":tr["checkpoint_sha256"]})
    choices=[r for r in scored if r["feasible"] and r["cost"]<p4["cost"]]
    best=min(choices,key=lambda r:(r["cost"],r["fid_std"],r["name"])) if choices else None
    table(root/"architecture_pareto.csv",[{**r,"pareto":r["name"] in {a["name"] for a in pareto(scored)}} for r in scored])
    save(root/"architecture"/"validated.json",scored)
    with (root/"architecture_search_history.jsonl").open("w") as f:
        for r in read(root/"architecture_registry.json"): f.write(json.dumps(r)+"\n")
    save(root/"P5"/"stage_status.json",{"stage":"P5","status":"complete" if best else "no_feasible_candidate",
         "attempted":len(read(root/"architecture_registry.json")),"trained":len(rows),"validated":len(scored),
         "selected":best,"input_P4_sha256":sha(root/"layer_schedule.json"),"next":"freeze-final",
         "quality_constraints":{"fid_upper":p3["fid_std"]+cfg["max_fid_increase"],"accuracy_lower":p3["class_acc"]-cfg["max_accuracy_drop"]}})
    print("selected architecture",best["name"] if best else "retain P4",flush=True)
