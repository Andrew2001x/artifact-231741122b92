from dataclasses import asdict
from itertools import product
from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
from scipy.special import expit, softmax

from .io import mnist, read, save, sha, splits, table
from .ledger import operator_cost, reference
from .operators import Arithmetic, EXP, NORM, RECIP, SILU, design


def profile(cfg):
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    from .model import Backbone, Routes, noise, schedule
    root=Path(cfg["run_dir"])
    root.mkdir(parents=True,exist_ok=True)
    teacher=Backbone(cfg)
    from .datasets import load_dataset,stratified_splits
    images,labels=load_dataset(cfg,'train')
    partition=stratified_splits(labels,cfg)
    np.savez(root/"split_indices.npz",**partition)
    ids=partition["calibration"]
    ts,_=schedule(cfg["steps"])
    routes=Routes({}, {},capture=True)
    traced=teacher.model(routes)
    def apply(p,x,t,y):
        return traced.apply({"params":p},x,t,y,mutable=["profile"])
    run=jax.jit(apply)
    probe_data={}
    B=cfg["batch"]
    for start in range(0,len(ids),B):
        si=ids[start:start+B]
        real=jnp.asarray(images[si],dtype=jnp.float32)/127.5-1
        t=ts[np.arange(start,start+len(si))%len(ts)]
        a=jnp.array(teacher.alpha[t]).reshape(-1,1,1,1)
        x=jnp.sqrt(a)*real+jnp.sqrt(1-a)*noise(cfg["seed"]+1000,si,teacher.image_shape)
        y=jnp.asarray(labels[si],dtype=jnp.int32)
        pred,stats=run(teacher.weights,x,jnp.asarray(t),y)
        if not np.isfinite(np.asarray(pred)).all(): raise ValueError("nonfinite teacher prediction")
        if start==0:
            exact=jax.jit(teacher.teacher.apply)({"params":teacher.weights},x,jnp.asarray(t),y)
            bare=teacher.model(Routes({},{}))
            ctrl=jax.jit(bare.apply)({"params":teacher.weights},x,jnp.asarray(t),y)
            diff=np.asarray(ctrl-exact)
            rmse=float(np.sqrt(np.mean(diff**2)))
            peak=float(np.max(np.abs(diff)))
            capture_peak=float(np.max(np.abs(np.asarray(pred-exact))))
            if not np.allclose(np.asarray(ctrl),np.asarray(exact),rtol=5e-4,atol=2e-4):
                raise ValueError(f"instrumented teacher differs from source: rmse={rmse}, max={peak}")
        for path,val in flatten_dict(stats["profile"]).items():
            probe_data.setdefault("/".join(path),[]).append(np.asarray(val[0]))
    np.savez_compressed(root/"calibration_activations.npz",**{k:np.concatenate(v) for k,v in probe_data.items()})
    d={**teacher.summary,"actual_timesteps":ts.tolist(),"teacher_calls_per_step":1,
       "adapter_parity_batch":min(B,len(ids)),"adapter_rmse":rmse,"adapter_max_abs":peak,
       "activation_capture_max_abs_difference":capture_peak,
       "calibration_images":len(ids),"groupnorm_epsilon":cfg['group_epsilon'],"events":routes.events,
       "devices":[str(x) for x in jax.devices()],"python":sys.version,"platform":platform.platform(),
       "jax":jax.__version__,"numpy":np.__version__}
    save(root/('calibration-profile.json' if cfg.get('dataset')=='cifar10' else 'profile.json'),d)
    print("profile",teacher.summary,"max adapter difference",peak,flush=True)
    return d


def count_table(cfg):
    e,v=cfg["group_epsilon"],cfg["variance_upper"]
    rows=[]
    for family,items,shapes in [
        ("silu",SILU,[(1,1)]),("exp",EXP,[(1,1)]),
        ("softmax",list(product(EXP,RECIP)),[(1,b) for b in cfg["row_lengths"]]),
        ("groupnorm",NORM,[(1,b) for b in (784,1568,3136)])]:
        for choice in items:
            for a,b in shapes:
                g=operator_cost(family,choice,a,b,e,v)
                base=reference(family,a,b)
                rows.append(dict(kind="theoretical",family=family,choice=choice if isinstance(choice,str) else "+".join(choice),
                                 rows=a,width=b,**asdict(g),paper_Lf=base[0],paper_Lr=base[1],paper_Lc=base[2],
                                 matched_Lf=base[0]+(a*b if family=="groupnorm" else 0),
                                 matched_Lr=base[1]+(a*b if family=="groupnorm" else 0),matched_Lc=base[2],
                                 opens=None,mac_checks=None,preprocessing_bytes=None))
    return rows


def probe(cfg,specs,observed):
    rng=np.random.default_rng(cfg["seed"])
    errors=[]
    valid={}
    n=cfg["operator_points"]
    def record(key,case,precision,y,target,ok=True,**extra):
        delta=np.asarray(y,np.float64)-target
        finite=np.isfinite(delta).all()
        valid[key]=valid.get(key,True) and bool(finite and ok)
        errors.append(dict(kind="local_measured",choice=key,case=case,precision=precision,
                           elements=delta.size,mae=float(np.mean(abs(delta))) if finite else None,
                           worst=float(np.max(abs(delta))) if finite else None,valid=bool(finite and ok),**extra))
    def fail(key,case,precision,exc):
        valid[key]=False
        errors.append(dict(kind="local_measured",choice=key,case=case,precision=precision,valid=False,reason=str(exc)))
    for key in (*SILU,*EXP):
        is_exp=key in EXP
        grid=np.linspace(-14 if is_exp else -12,0 if is_exp else 12,n)
        samples=[("uniform",grid),("tails",np.array([-64.,-32.,-14.,-3.,0.] if is_exp else [-64.,-12.,-3.,0.,3.,12.,64.]))]
        raw=[]
        for path,x in observed.items():
            if is_exp and path.endswith("/softmax"): raw.append((x-x.max(axis=-1,keepdims=True)).ravel())
            if not is_exp and path.split("/")[-1].startswith("act_"): raw.append(x.ravel())
        if raw: samples.append(("teacher_calibration",np.concatenate(raw)))
        for case,x in samples:
            target=np.exp(x) if is_exp else x*expit(x)
            for mode in ("fp32","fx24"):
                ar=Arithmetic(fixed=mode=="fx24")
                try:
                    y=ar.decode(ar.scalar(ar.encode(x),specs[key]))
                    ok=(np.all(y>=0) and np.all(y<=1+1e-7) and np.all(abs(y[x==0]-1)<1e-7)) if is_exp else True
                    record(key,case,mode,y,target,ok)
                except (OverflowError,FloatingPointError) as exc: fail(key,case,mode,exc)
    for b in cfg["row_lengths"]:
        rows=rng.normal(0,2,size=(int(np.ceil(n/b)),b))
        stress=np.zeros((4,b))
        stress[1,0]=64
        stress[2,1:]=-64
        stress[3]=np.linspace(-80,80,b)
        inputs=[("random",rows),("extreme_equal",stress)]
        real=[x for k,x in observed.items() if k.endswith("/softmax") and x.shape[-1]==b]
        if real: inputs.append(("teacher_calibration",np.concatenate(real)))
        for exp,recip in product(EXP,RECIP):
            key=f"{exp}+{recip}"
            for case,x in inputs:
                target=softmax(x.astype(np.float64),axis=-1)
                for mode in ("fp32","fx24"):
                    ar=Arithmetic(fixed=mode=="fx24")
                    try:
                        y=ar.decode(ar.softmax(ar.encode(x),specs,exp,recip))
                        err=float(np.max(abs(y.sum(axis=-1)-1)))
                        ok=valid[exp] and y.min()>=0 and err<=cfg["max_row_sum_error"]
                        record(key,f"{case}_b{b}",mode,y,target,ok,row_sum_max=err,min_probability=float(y.min()))
                    except (OverflowError,FloatingPointError) as exc: fail(key,f"{case}_b{b}",mode,exc)
    eps=cfg["group_epsilon"]
    for key in NORM:
        variance=np.geomspace(eps,cfg["variance_upper"],n)
        cases=[("gain_grid",variance)]
        data=[v.ravel()+eps for k,v in observed.items() if k.endswith("/variance")]
        if data: cases.append(("teacher_variance",np.concatenate(data)))
        for case,x in cases:
            for mode in ("fp32","fx24"):
                ar=Arithmetic(fixed=mode=="fx24")
                try:
                    y=ar.decode(ar.table(ar.encode(x),specs[key]))
                    record(key,case,mode,y,1/np.sqrt(x),bool(y.min()>0),
                           upper_domain_excursions=int(np.sum(x>cfg["variance_upper"])))
                except (OverflowError,FloatingPointError) as exc: fail(key,case,mode,exc)
        # End-to-end normalization stress with epsilon, affine and both scaling operations.
        x=rng.normal(size=(8,784)) if key==NORM[0] else group_fixture.copy()
        x[0]=0.; x[1]=.35; x[2]*=1e-4; x[3]*=20
        if key==NORM[0]: group_fixture=x.copy()
        # Reuse exactly the same rows for every candidate.
        x=group_fixture
        target=(x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+eps)*.85+.13
        for mode in ("fp32","fx24"):
            ar=Arithmetic(fixed=mode=="fx24")
            try:
                y=ar.decode(ar.norm(ar.encode(x),specs[key],(1,),784,eps,ar.encode(.85),ar.encode(.13)))
                record(key,"constant_near_zero_extreme_groups",mode,y,target)
            except (OverflowError,FloatingPointError) as exc: fail(key,"group_stress",mode,exc)
    return errors,valid


def run(cfg):
    root=Path(cfg["run_dir"])
    root.mkdir(parents=True,exist_ok=True)
    tic=time.monotonic()
    costs=count_table(cfg)
    table(root/"operator_costs.csv",costs)
    specs=design(cfg["row_lengths"],cfg["group_epsilon"],cfg["variance_upper"])
    save(root/"operator_coefficients.json",specs)
    shapes=profile(cfg)
    with np.load(root/"calibration_activations.npz") as obs:
        errors,valid=probe(cfg,specs,dict(obs.items()))
    table(root/"operator_errors.csv",errors)
    cohorts={"silu":list(SILU),"exp":list(EXP),"softmax":[f"{e}+{r}" for e,r in product(EXP,RECIP)],"groupnorm":list(NORM)}
    eligible={k:[v for v in vs if valid.get(v,False)] for k,vs in cohorts.items()}
    audit=sha("operator_design_audit.md")
    reg=[dict(operator_id=x,family=k,role="new",design_origin="public collocation or constrained offline fit",
              math_and_dag="operator_design_audit.md",design_sha256=audit,coefficient_file="operator_coefficients.json",
              backend_mapping_status="primitive_composition_only",uses_fssdm_approximation=False,
              children=x.split("+") if "+" in x else [],search_eligible=valid.get(x,False)) for k,vs in cohorts.items() for x in vs]
    save(root/"operator_registry.json",reg)
    # Compare only like input shape, precision and data stream.
    front={}
    for family,keys in eligible.items():
        for b in sorted({c["width"] for c in costs if c["family"]==family}):
            pts=[]
            for key in keys:
                case={"silu":"uniform","exp":"uniform","softmax":f"random_b{b}","groupnorm":"gain_grid"}[family]
                err=next(r["mae"] for r in errors if r["choice"]==key and r["case"]==case and r["precision"]=="fx24")
                c=next(r for r in costs if r["choice"]==key and r["width"]==b)
                pts.append((key,(c["products"],c["shifts"],c["comparisons"],err)))
            front[f"{family}/{b}"]=[k for k,v in pts if not any(all(a<=b for a,b in zip(w,v)) and w!=v for _,w in pts)]
    save(root/"operator_pareto.json",front)
    status={"stage":"P2","status":"complete" if all(eligible.values()) else "no_feasible_candidate",
            "eligible":eligible,"attempted":len(valid),"failed":sum(not x for x in valid.values()),
            "budget":{"grid_points":cfg["operator_points"],"calibration_images":cfg["calibration"]},
            "wall_seconds":time.monotonic()-tic,"checkpoint":shapes["checkpoint_sha256"],"audit_sha256":audit,
            "next":"search-global" if all(eligible.values()) else None}
    save(root/"P2"/"stage_status.json",status)
    print(json.dumps(status),flush=True)
