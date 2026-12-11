"""Five-step operator choices, calibration, and measured nonlinear SHARK costs."""
from itertools import product
from pathlib import Path

import numpy as np
from .io import read, save, sha
from .operators import Arithmetic, EXP, NORM, RECIP, SILU

OUT = Path("results/site_nas_v1")
AUDIT = Path("results/all_approx/route_audit.json")
FROZEN = Path("results/all_approx/frozen.json")
EXPS = (*EXP, "e_pow4")
GROUPS = np.array([3]*35 + [4]*2 + [8] + [3]*25, np.int32)
UNIFORMS = {"uniform": ("s_gate","e_pow4","r_secant","g_quadratic"),
            "G01": ("s_secant","e_secant","r_secant","g_secant"),
            "G29": ("s_gate","e_secant","r_secant","g_quadratic"),
            "G10": ("s_secant","e_bucket","r_secant","g_secant"),
            "G35": ("s_gate","e_secant","r_residual","g_quadratic")}


def families():
    sites = read(AUDIT)["sites"]
    ordered = [sorted(k for k,v in sites.items() if v["family"]==f)
               for f in ("silu","softmax","groupnorm")]
    if [len(x) for x in ordered] != [35,2,25]:
        raise ValueError("Unexpected frozen network")
    return ordered


def slots():
    a,e,n = families()
    return {(site,col): ix for ix,(site,col) in enumerate(
        [(k,0) for k in a]+[(k,1) for k in e]+[(k,2) for k in e]+[(k,3) for k in n])}


def decode(action, pairs):
    a=np.asarray(action,dtype=np.int32)
    if a.shape!=(63,) or np.any(a<0) or np.any(a>=GROUPS):
        raise ValueError("Invalid site choices")
    joint=[RECIP.index(v) for v in pairs[a[37]]]
    return np.r_[a[:37],joint,a[38:]].astype(np.int32)


def policies(action,pairs):
    code=decode(action,pairs)
    a,e,n=families()
    result={k:{"silu":SILU[code[i]]} for i,k in enumerate(a)}
    result.update({k:{"exp":EXPS[code[35+i]],"recip":RECIP[code[37+i]]} for i,k in enumerate(e)})
    result.update({k:{"norm":NORM[code[39+i]]} for i,k in enumerate(n)})
    return result


def uniform(name,pairs):
    a,e,r,n=UNIFORMS[name]
    return [SILU.index(a)]*35+[EXPS.index(e)]*2+[pairs.index([r,r])]+[NORM.index(n)]*25


def measured(action,pairs,costs,sites,fields=("key_B","comm_B")):
    total=np.zeros(len(fields),dtype=float)
    for site,p in policies_fast(action,pairs,sites):
        event=sites[site]
        shape=event["shape"][1:]
        if event["family"]=="softmax":
            family="softmax"; shape=[*shape,1]
        else:
            family="norm_affine" if event["family"]=="groupnorm" else "silu"
            if len(shape)==1: shape=[1,1,*shape]
        key="|".join(map(str,[family,p,*shape]))
        record=costs[key]
        total += [record[field] for field in fields]
    return total*5


def policies_fast(action,pairs,sites):
    code=decode(action,pairs)
    for family,start,options in (("silu",0,SILU),("softmax",35,EXPS),("groupnorm",39,NORM)):
        for i,site in enumerate(sorted(k for k,v in sites.items() if v["family"]==family)):
            choice=options[code[start+i]]
            if family=="softmax": choice+="-"+RECIP[code[37+i]]
            yield site,choice


def calibrate():
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    from .all_approx import cfg_data, checkpoint, GRID, PREV
    from .model import Backbone, Routes, noise
    from .search import Sampler
    from .io import mnist
    cfg=cfg_data(); bb=Backbone(cfg); m=read(FROZEN)["model"]
    coeff=read("results/operator_coefficients.json"); coeff["e_pow4"]={"kind":"pow4"}
    weights=checkpoint(m["checkpoint"])
    if sha(m["checkpoint"])!=m["checkpoint_sha256"]:
        raise ValueError("Calibration checkpoint mismatch")
    route=Routes(coeff,{"*":m["policy"]},capture=True,drop=m["drop"])
    route.ops=Arithmetic(jnp,parallel_lookup=True)
    net=bb.model(route,{"base_channels":32,"num_res_blocks":1})
    _, att, _=families()
    @jax.jit
    def step(x,y,t,a,ap):
        eps,trace=net.apply({"params":weights},x,jnp.full(y.shape,t,jnp.int32),y,mutable=["profile"])
        traced={"/".join(k):v[0] for k,v in flatten_dict(trace["profile"]).items()}
        nxt,_=Sampler._ddim(x,eps,a,ap)
        return nxt,tuple(traced[k] for k in att)
    with np.load("results/split_indices.npz") as splits:
        ids=splits["calibration"]
        if any(np.intersect1d(ids,splits[k]).size for k in ("validation","pilot","classifier_train")):
            raise ValueError("calibration overlap")
    _,labels=mnist(cfg["asset_dir"]); rows=[[],[]]
    for start in range(0,len(ids),8):
        idx=ids[start:start+8]; y=np.asarray(labels[idx],np.int32); x=noise(74213,idx)
        for t,prev in zip(GRID,PREV):
            x,tr=step(x,y,t,bb.alpha[t],bb.alpha[prev])
            for i,v in enumerate(tr): rows[i].append(np.asarray(v))
    ref=Arithmetic()
    errors={}
    for k,buf in zip(att,rows):
        raw=np.concatenate(buf); z=raw-raw.max(-1,keepdims=True)
        errors[k]={}
        for r in RECIP:
            err=[]
            for e in EXPS:
                ex=ref.scalar(z,coeff[e]); exact=ex/ex.sum(-1,keepdims=True)
                out=ref.softmax(raw,coeff,e,r)
                if not np.isfinite(out).all(): raise ValueError("nonfinite calibration")
                err.append(float(np.abs(out-exact).mean()))
            errors[k][r]=float(np.mean(err))
    pairs=[list(v) for v in product(RECIP,repeat=2)]
    protected=[[r,r] for r in ("r_secant","r_residual")]
    def error(pair): return sum(errors[att[i]][r] for i,r in enumerate(pair))/2
    others=sorted((p for p in pairs if p not in protected),key=error)
    if error(others[-1])==error(others[-2]):
        import time
        while not (OUT/"cost-table.json").is_file(): time.sleep(5)
        costs=read(OUT/"cost-table.json")
        widths=[read(AUDIT)["sites"][k]["shape"][-1] for k in att]
        def comm(pair):
            return sum(costs[f"softmax|{e}-{r}|{b}|{b}|1"]["comm_B"]
                       for b,r in zip(widths,pair) for e in EXPS)
        others.sort(key=lambda p:(error(p),comm(p),p))
    kept=protected+others[:6]
    save(OUT/"space.json",dict(pairs=kept,rejected=others[-1],errors=errors,
         ranking=[{"pair":p,"mae":error(p)} for p in sorted(pairs,key=error)],
         paths=att,calibration_images=len(ids),rows=[sum(len(x) for x in a) for a in rows],
         checkpoint_sha256=m["checkpoint_sha256"],groups=GROUPS.tolist(),sites=64,logits=int(GROUPS.sum()),
         configurations=str(3**35*2**4*2**3*3**25),calibration_seed=74213))
    print("Kept eight reciprocal pairs; excluded",others[-1],flush=True)

if __name__=="__main__":
    calibrate()
