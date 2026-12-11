"""Evaluate public schedules using the released EMA and its original DDIM equations."""

import argparse
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from .io import mnist,read,save,sha
from .ledger import Gates,operator_cost,reference
from .model import Backbone,Routes,STAGES,noise,schedule,stage
from .operators import SILU,EXP,RECIP,NORM


KEYS=("silu","exp","recip","norm")
OPTIONS=(SILU,EXP,RECIP,NORM)


def global_policies(root):
    reg=read(root/"P2"/"stage_status.json")
    if reg["status"]!="complete": raise ValueError("P2 gates incomplete")
    s=reg["eligible"]
    result=[]
    for a,composite,g in product(s["silu"],s["softmax"],s["groupnorm"]):
        e,r=composite.split("+")
        if e not in s["exp"]: raise ValueError("missing exponential child")
        result.append(dict(zip(KEYS,(a,e,r,g))))
    return result


def encode_policy(p):
    rows=[]
    for group in STAGES:
        v=p.get(group,p.get("*"))
        rows.append([options.index(v[key]) for key,options in zip(KEYS,OPTIONS)])
    return np.array(rows,dtype=np.int32)


def cost(cfg,profile,policies,drop=()):
    agg=Gates()
    ref=np.zeros(3,dtype=np.int64)
    for policy in policies:
        for path,event in profile["events"].items():
            if any(path.startswith(d+"/AttentionBlock_0/") for d in drop): continue
            v=policy.get(event["stage"],policy.get("*"))
            shape=event["shape"][1:]
            family=event["family"]
            if family=="groupnorm":
                a=8; b=int(np.prod(shape))//a; choice=v["norm"]
            elif family=="softmax":
                b=shape[-1]; a=int(np.prod(shape[:-1])); choice=(v["exp"],v["recip"])
            else:
                a=1; b=int(np.prod(shape)); choice=v["silu"]
            g=operator_cost(family,choice,a,b,cfg["group_epsilon"],cfg["variance_upper"])
            agg=agg.then(g)
            term=np.array(reference(family,a,b))
            if family=="groupnorm":
                # Table I's normalization core ends at the normalized element.
                # Both local circuits include learned, private per-channel affine.
                term+=np.array([a*b,a*b,0])
            ref+=term
    return dict(zip(("Lf","Lr","Lc"),agg.vector())),dict(zip(("Lf","Lr","Lc"),ref.tolist()))


class Sampler:
    def __init__(self,cfg,*,drop=(),overrides=None,weights=None):
        self.cfg=cfg
        self.root=Path(cfg["run_dir"])
        self.specs=read(self.root/"operator_coefficients.json")
        self.backbone=Backbone(cfg)
        self.weights=self.backbone.weights if weights is None else weights
        self.routes=Routes(self.specs,{},dynamic=True,drop=drop)
        self.net=self.backbone.model(self.routes,overrides)
        self.step=jax.jit(self._step)
        self.native_step=jax.jit(self._native_step)
        self.predict=jax.jit(self._predict)
        self.teacher=jax.jit(self.backbone.teacher.apply)
        self.images,self.labels=mnist(cfg["asset_dir"])
        with np.load(self.root/"split_indices.npz") as r: self.ids={k:r[k] for k in r}
        self.compilation={}

    def _predict(self,p,x,t,y,codes):
        self.routes.codes=codes
        try: return self.net.apply({"params":p},x,t,y)
        finally: self.routes.codes=None

    def _step(self,p,x,t,y,codes,a,prev):
        eps=self._predict(p,x,t,y,codes)
        return self._ddim(x,eps,a,prev)

    def _native_step(self,p,x,t,y,codes,a,prev):
        eps=self.backbone.teacher.apply({"params":p},x,t,y)
        return self._ddim(x,eps,a,prev)

    @staticmethod
    def _ddim(x,eps,a,prev):
        x0=jnp.clip((x-jnp.sqrt(1-a)*eps)/jnp.sqrt(a),-1.,1.)
        out=jnp.sqrt(prev)*x0+jnp.sqrt(1-prev)*eps
        return out,jnp.all(jnp.isfinite(eps)) & jnp.all(jnp.isfinite(out))

    def paired_error(self,policy):
        ids=self.ids["calibration"][:self.cfg["smoke"]]
        t=schedule(self.cfg["steps"])[0][np.arange(len(ids))%self.cfg["steps"]]
        a=jnp.asarray(self.backbone.alpha[t]).reshape(-1,1,1,1)
        x=jnp.sqrt(a)*(jnp.asarray(self.images[ids,...,None])/127.5-1)+jnp.sqrt(1-a)*noise(9042,ids)
        y=jnp.asarray(self.labels[ids],dtype=jnp.int32)
        target=self.teacher({"params":self.backbone.weights},x,t,y)
        out=self.predict(self.weights,x,t,y,encode_policy(policy))
        return float(jnp.mean((out-target)**2))

    def generate(self,policies,ids,labels,seed,steps,outpath):
        times,previous=schedule(steps)
        if policies is None:
            # -1 identifies the original teacher graph in the saved routing tensor.
            codes=np.full((steps,len(STAGES),len(KEYS)),-1,dtype=np.int32)
            step,weights=self.native_step,self.backbone.weights
        else:
            if len(policies)!=steps: raise ValueError("one public route required per reverse step")
            codes=np.stack([encode_policy(v) for v in policies])
            step,weights=self.step,self.weights
        B=self.cfg["batch"]
        images=[]
        start=time.monotonic()
        for pos in range(0,len(ids),B):
            ii=ids[pos:pos+B]; yy=labels[pos:pos+B]
            valid=len(ii)
            if valid<B:
                ii=np.pad(ii,(0,B-valid),mode="edge"); yy=np.pad(yy,(0,B-valid),mode="edge")
            x=noise(seed,ii); y=jnp.asarray(yy,dtype=jnp.int32)
            ok=jnp.array(True)
            for k,(t,prev) in enumerate(zip(times,previous)):
                x,good=step(weights,x,jnp.full((B,),t,dtype=jnp.int32),y,codes[k],
                                 self.backbone.alpha[t],self.backbone.alpha[prev])
                ok=ok & good
            if not bool(ok): raise FloatingPointError("nonfinite denoiser or DDIM state")
            images.append(np.clip((np.asarray(x[:valid,:,:,0])+1)*.5,0,1))
        elapsed=time.monotonic()-start
        outpath.parent.mkdir(parents=True,exist_ok=True)
        tmp=outpath.with_suffix(".partial.npz")
        np.savez_compressed(tmp,images=np.concatenate(images),labels=labels,reference_indices=ids,
                            seed=seed,timesteps=times,previous_timesteps=previous,codes=codes)
        tmp.replace(outpath)
        return elapsed


def generate_global(cfg,shard=0,workers=1):
    root=Path(cfg["run_dir"])
    candidates=global_policies(root)
    if len(candidates)>cfg["global_budget"]: raise ValueError("candidate count exceeds preregistered budget")
    profile=read(root/"profile.json")
    sampler=Sampler(cfg)
    for ix,p in enumerate(candidates):
        if ix%workers!=shard: continue
        name=f"G{ix:02d}"
        dest=root/"global"/name
        if (dest/"run.json").exists(): continue
        base={"*":p}
        sched=[base]*cfg["steps"]
        counts,ref=cost(cfg,profile,sched)
        state={"name":name,"policy":base,"counts_nonlinear":counts,"reference_nonlinear":ref,
               "kind":"local_measured","checkpoint_sha256":cfg["release_sha256"],"precision":"fp32",
               "timestep_list":schedule(cfg["steps"])[0].tolist(),"phase":"pilot","status":"running"}
        save(dest/"config.json",state)
        try:
            state["eps_teacher_mse"]=sampler.paired_error(base)
            if not np.isfinite(state["eps_teacher_mse"]): raise FloatingPointError("nonfinite paired error")
            for split,part,n,seed in (("smoke","calibration",cfg["smoke"],cfg["seed"]+101),
                                      ("pilot","pilot",cfg["pilot"],cfg["seed"]+201)):
                ids=sampler.ids[part][:n]
                path=dest/f"{split}.npz"
                if not path.exists():
                    state[f"{split}_runtime_s"]=sampler.generate(sched,ids,sampler.labels[ids],seed,cfg["steps"],path)
            state["status"]="sampled"
        except (FloatingPointError,OverflowError) as exc:
            state["status"]="numerical_failure"; state["reason"]=str(exc)
        save(dest/"run.json",state)
        print(name,state["status"],state.get("eps_teacher_mse"),flush=True)


def diagnostics(cfg):
    root=Path(cfg["run_dir"])
    if not global_policies(root): raise ValueError("no eligible P2 families")
    s=Sampler(cfg)
    ids=s.ids["calibration"][:cfg["smoke"]]
    y=jnp.asarray(s.labels[ids],dtype=jnp.int32)
    ts=schedule(cfg["steps"])[0]
    t=ts[np.arange(len(ids))%len(ts)]
    a=jnp.asarray(s.backbone.alpha[t]).reshape(-1,1,1,1)
    x=jnp.sqrt(a)*(jnp.asarray(s.images[ids,...,None])/127.5-1)+jnp.sqrt(1-a)*noise(9042,ids)
    target=s.teacher({"params":s.weights},x,t,y)
    rows=[]
    for name,p in (("silu",{"silu":"s_secant"}),("exp",{"exp":"e_secant"}),
                   ("reciprocal",{"recip":"r_secant"}),("softmax",{"exp":"e_secant","recip":"r_secant"}),
                   ("groupnorm",{"norm":"g_secant"})):
        net=s.backbone.model(Routes(s.specs,{"*":p}))
        eps=jax.jit(net.apply)({"params":s.weights},x,t,y)
        err=float(jnp.mean((eps-target)**2))
        if not np.isfinite(err): raise FloatingPointError(name)
        rows.append({"diagnostic":name,"policy":p,"eps_teacher_mse":err,"n":len(ids)})
    save(root/"hybrid_diagnostics.json",{"role":"exact_hybrid_diagnostic","rows":rows,"sample_ids":ids.tolist(),"times":t.tolist()})
    print(rows,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default=os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml"))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--diagnostics",action="store_true")
    a=parser.parse_args()
    from .cli import config
    cfg=config(Path(a.config))
    if a.diagnostics: diagnostics(cfg)
    else: generate_global(cfg,a.shard,a.workers)
