"""Matched 7,100-update retraining, joint NAS and fixed-circuit pilot training."""
import argparse
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .all_approx import GRID, PREV, TRAIN_STATES, cfg_data, checkpoint, save_checkpoint
from .all_approx_image_fit import ConditionalCritic
from .datasets import load_dataset, require_secure_backend
from .fair_ddpm_objective import COST_FIELDS, search_loss
from .fair_ddpm_train import BATCH, LEARNING_RATE, TrainingData, atomic_state, write_status
from .io import read, save, sha, table
from .joint_fss_routes import forward_model
from .joint_fss_space import CHOICES, FORMAL, GROUPS, OLD, OUT, PILOT_UPDATES, SEARCH, START, Prices, Space
from .model import Backbone, noise
from .search import Sampler


def trajectory(predict, bb):
    grid=(jnp.asarray(GRID),jnp.asarray(bb.alpha[GRID]),jnp.asarray(bb.alpha[PREV]))
    def run(w,z,y):
        def step(x, entry):
            t,a,ap=entry
            eps=predict(w,x,jnp.full(y.shape,t,jnp.int32),y)
            out=Sampler._ddim(x,eps,a,ap)[0]
            return out,out
        _,states=jax.lax.scan(jax.checkpoint(step),z,grid)
        return jnp.swapaxes(states,0,1)
    return run


def make_optimizer(lr):
    return optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=1e-4))


def prepare_stage(phase, predict, bb, w, seed):
    run=trajectory(predict,bb)
    if phase=="image":
        critic=ConditionalCritic(bb.spec.num_classes)
        disc=critic.init(jax.random.PRNGKey(seed),jnp.zeros((1,*bb.image_shape)),jnp.zeros(1,jnp.int32))["params"]
        gen=optax.chain(optax.clip_by_global_norm(2.),optax.adamw(4e-5,b1=.5,b2=.99,weight_decay=1e-5))
        dis=optax.chain(optax.clip_by_global_norm(4.),optax.adamw(1e-4,b1=.5,b2=.99,weight_decay=1e-5))
        @jax.jit
        def update(state,z,y,target,real):
            params,ema,disc,gs,ds=state
            if bb.spec.name=='cifar10':
                micro=2
                zz=z.reshape((-1,micro,*z.shape[1:]));yy=y.reshape((-1,micro))
                def sample(_,batch):return None,jnp.clip(run(params,*batch)[:,-1],-1.,1.)
                _,chunks=jax.lax.scan(sample,None,(zz,yy));fake=chunks.reshape(z.shape)
            else:fake,back=jax.vjp(lambda q:jnp.clip(run(q,z,y)[:,-1],-1.,1.),params)
            ce=lambda logits:optax.softmax_cross_entropy_with_integer_labels(logits,y).mean()
            def dloss(q):
                r,cls,_=critic.apply({"params":q},real,y)
                f,_,_=critic.apply({"params":q},jax.lax.stop_gradient(fake),y)
                return jax.nn.softplus(-r).mean()+jax.nn.softplus(f).mean()+ce(cls)
            dl,dv=jax.value_and_grad(dloss)(disc)
            change,ds=dis.update(dv,ds,disc); disc=optax.apply_updates(disc,change)
            target_features=critic.apply({"params":disc},real,y)[2].mean(0)
            def gloss(img):
                score,cls,feat=critic.apply({"params":disc},img,y)
                return (jax.nn.softplus(-score).mean()+.8*ce(cls)+4*jnp.abs(img-target).mean()
                        +.3*jnp.abs(feat.mean(0)-target_features).mean())
            gl,gx=jax.value_and_grad(gloss)(fake)
            if bb.spec.name=='cifar10':
                def backward(acc,batch):
                    az,ay,ag=batch
                    _,pull=jax.vjp(lambda q:jnp.clip(run(q,az,ay)[:,-1],-1.,1.),params)
                    grad,=pull(ag)
                    return jax.tree_util.tree_map(jnp.add,acc,grad),None
                dw,_=jax.lax.scan(backward,jax.tree_util.tree_map(jnp.zeros_like,params),
                                 (zz,yy,gx.reshape((-1,micro,*gx.shape[1:]))))
            else:dw,=back(gx)
            change,gs=gen.update(dw,gs,params); params=optax.apply_updates(params,change)
            ema=jax.tree_util.tree_map(lambda a,b:a+.01*(b-a),ema,params)
            return (params,ema,disc,gs,ds),jnp.stack([gl,dl])
        return (w,w,disc,gen.init(w),dis.init(disc)),update
    opt=(make_optimizer(1e-4) if phase=="transition" else
         optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-5,weight_decay=1e-5)))
    if phase=="transition":
        def loss(w,x,t,y,target,eps,a,ap):
            pred=predict(w,x,t,y)
            out=Sampler._ddim(x,pred,a,ap)[0]
            scale=jnp.maximum(jnp.abs(jnp.sqrt(1-ap)-jnp.sqrt(ap/a)*jnp.sqrt(1-a)),.01)
            return .8*jnp.square((out[:24]-target)/scale).mean()+.2*jnp.square(pred[24:]-eps).mean()
    else:
        def loss(w,states,y):
            pred=run(w,states[:,0],y)
            return jnp.square(pred-states[:,1:]).mean()+jnp.abs(pred[:,-1]-states[:,-1]).mean()
    @jax.jit
    def update(state,*batch):
        terminal_ema=phase=='terminal' and bb.spec.name=='cifar10'
        params,st=state[:2]
        if bb.spec.name=='cifar10' and phase=='transition':
            x,t,y,target,eps,a,ap=batch
            targets=jnp.concatenate([target,jnp.zeros_like(eps)])
            noises=jnp.concatenate([jnp.zeros_like(target),eps])
            weight=jnp.where(jnp.arange(len(x))<24,.8/24,.2/8)
            teacher=jnp.arange(len(x))<24
            micro=4
            arrays=tuple(v.reshape((-1,micro,*v.shape[1:])) for v in (x,t,y,targets,noises,weight,teacher))
            def micro_loss(w,x,t,y,target,eps,weight,teacher):
                prediction=predict(w,x,t,y);out=Sampler._ddim(x,prediction,a,ap)[0]
                coefficient=jnp.maximum(jnp.abs(jnp.sqrt(1-ap)-jnp.sqrt(ap/a)*jnp.sqrt(1-a)),.01)
                axis=tuple(range(1,out.ndim))
                errors=jnp.where(teacher,jnp.square((out-target)/coefficient).mean(axis),
                                 jnp.square(prediction-eps).mean(axis))
                return jnp.sum(weight*errors)
            def chunk(acc,values):
                val,g=jax.value_and_grad(micro_loss)(params,*values)
                return jax.tree_util.tree_map(jnp.add,acc,g),val
            grad,values=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,params),arrays);value=values.sum()
        elif bb.spec.name=='cifar10' and phase=='terminal':
            states,y=batch;micro=2
            def chunk(acc,values):
                val,g=jax.value_and_grad(loss)(params,*values)
                return jax.tree_util.tree_map(jnp.add,acc,g),val
            grad,values=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,params),
                 (states.reshape((-1,micro,*states.shape[1:])),y.reshape((-1,micro))))
            grad=jax.tree_util.tree_map(lambda g:g/len(values),grad);value=values.mean()
        else:value,grad=jax.value_and_grad(loss)(params,*batch)
        delta,st=opt.update(grad,st,params)
        params=optax.apply_updates(params,delta)
        if terminal_ema:
            ema=jax.tree_util.tree_map(lambda old,new:.99*old+.01*new,state[2],params)
            return (params,st,ema),jnp.atleast_1d(value)
        return (params,st),jnp.atleast_1d(value)
    return ((w,opt.init(w),w) if phase=='terminal' and bb.spec.name=='cifar10' else (w,opt.init(w))),update


class Batches:
    def __init__(self,cfg,bb,seed):
        self.bb,self.seed=bb,seed
        self.real,self.y=load_dataset(cfg,"train")
        with np.load(Path(cfg.get("split_indices",Path(cfg["run_dir"])/"split_indices.npz"))) as f:
            self.ids=f["classifier_train"]
        self.classes=[self.ids[self.y[self.ids]==i] for i in range(bb.spec.num_classes)]
        with np.load(TRAIN_STATES) as f: self.states,self.labels=f["states"],f["labels"]
        if self.states.shape[:2]!=(32768,6): raise ValueError(self.states.shape)

    def batch(self,phase,i):
        seed=self.seed; n=len(self.states)
        if phase=="transition":
            rng=np.random.default_rng(np.random.SeedSequence([seed,i])); slot=int(rng.integers(5))
            t=int(GRID[slot]); a=self.bb.alpha[t]; ap=self.bb.alpha[PREV[slot]]
            c=rng.integers(n,size=24); ids=rng.choice(self.ids,8,replace=False)
            eta=noise(seed*100000+i,ids,self.bb.image_shape)
            x=jnp.sqrt(a)*(jnp.asarray(self.real[ids],jnp.float32)/127.5-1)+jnp.sqrt(1-a)*eta
            return (jnp.concatenate([self.states[c,slot],x]),jnp.full(32,t,jnp.int32),
                    np.r_[self.labels[c],self.y[ids]].astype(np.int32),self.states[c,slot+1],eta,a,ap)
        if phase=="image":
            rng=np.random.default_rng(np.random.SeedSequence([1559,seed,i]))
            c=rng.integers(n,size=32); y=self.labels[c].astype(np.int32)
            ids=[rng.choice(self.classes[t]) for t in y]
            return (self.states[c,0],y,np.clip(self.states[c,-1],-1.,1.),
                    self.real[ids].astype(np.float32)/127.5-1.)
        rng=np.random.default_rng(np.random.SeedSequence([seed,i,735193]))
        c=rng.integers(n,size=8)
        return self.states[c],self.labels[c].astype(np.int32)


def fit(role, ident, arm=None):
    pilot=role=="pilot"
    if pilot:
        folder=OUT/"pilots"/ident; codes=read(OUT/"roster.json")["architectures"][ident]; seed=735193
    else:
        seed=int(ident)
        if seed not in FORMAL: raise ValueError(seed)
        if arm and (role!='selected' or arm not in ('uniform','location','timestep')):raise ValueError(arm)
        folder=OUT/f"{arm or role}-{seed}"
        selection=OUT/'ablations'/arm/'selection.json' if arm else OUT/'selection.json'
        codes=read(selection)["codes"] if role=="selected" else None
        if role=='selected' and codes is None:raise ValueError('cannot train an infeasible selection')
    folder.mkdir(parents=True,exist_ok=True)
    cfg=cfg_data()
    declared=cfg.get("formal_retrain_phases",{})
    phases=(("terminal",int(cfg.get("candidate_adaptation_updates",PILOT_UPDATES))),) if pilot else (
        (("transition",int(declared["transition"])),("image",int(declared["image"])),
         ("terminal",int(declared["terminal"]))) if declared else
        (("transition",3000),("image",3500),("terminal",600)))
    config=dict(role=role,seed=seed,source_sha256=sha(START),codes=codes,phases=[list(z) for z in phases],
                calibration_sha256=sha(OUT/"route-check.json"),teacher=read(TRAIN_STATES.with_suffix(".json"))["file_sha256"])
    cfgfile=folder/"config.json"
    if cfgfile.exists() and read(cfgfile)!=config: raise ValueError("Changed training specification")
    save(cfgfile,config)
    bb=Backbone(cfg); predict=forward_model(bb,"official" if role=="official" else "selected",codes)
    data=Batches(cfg,bb,seed); source=START; offset=0
    target=sum(n for _,n in phases); begin=time.monotonic()
    for phase,count in phases:
        final=folder/("final.npz" if offset+count==target else f"{phase}.npz")
        mark=folder/(phase+".json")
        if mark.exists():
            if read(mark)["checkpoint_sha256"]!=sha(final): raise ValueError("Changed phase checkpoint")
            source=final; offset+=count; continue
        state,update=prepare_stage(phase,predict,bb,checkpoint(source),seed)
        ck=folder/(phase+".msgpack"); step=0
        if ck.exists(): state,step=serialization.from_bytes((state,0),ck.read_bytes())
        elapsed=0.; previous=folder/"status.json"
        if previous.exists(): elapsed=float(read(previous).get("active_seconds",0))
        phase_start=time.monotonic()
        for i in range(int(step),count):
            state,loss=update(state,*data.batch(phase,i))
            val=np.asarray(loss)
            if not np.isfinite(val).all(): raise FloatingPointError((phase,seed,i,val))
            if (i+1)%100==0 or i==0 or i+1==count:
                write_status(folder,offset+i+1,target,elapsed+time.monotonic()-phase_start,phase=phase,loss=val.tolist())
                print(role,seed,phase,i+1,val.tolist(),time.strftime("%T"),flush=True)
            if not pilot and bb.spec.name=='cifar10' and offset+i+1 in (1000,3000,7100,15000):
                save_checkpoint(folder/f'pilot-{offset+i+1}.npz',
                   state[1] if phase=='image' else state[2] if phase=='terminal' else state[0])
            if (i+1)%200==0 or i+1==count: atomic_state(ck,(state,i+1))
        save_checkpoint(final,state[1] if phase=="image" else state[2] if phase=='terminal' and bb.spec.name=='cifar10' else state[0])
        save(mark,dict(phase=phase,updates=count,source_sha256=sha(source),checkpoint_sha256=sha(final)))
        source=final; offset+=count
        del state,update
    save(folder/"complete.json",dict(**config,checkpoint=str(source),checkpoint_sha256=sha(source),updates=target))


def search(rank):
    if cfg_data().get('dataset')=='cifar10':
        from .cifar10_search import search as cifar_search
        return cifar_search(rank)
    seed=SEARCH[rank]; folder=OUT/f"search-{rank}"; folder.mkdir(exist_ok=True)
    cfg=cfg_data(); require_secure_backend(cfg)
    space=Space(); bb=Backbone(cfg); forward=forward_model(bb,"search")
    baseline=read(OUT/"secure/official.json")["metrics"]
    costs=Prices(space,read(OUT/"new-prices.json"),[baseline[k] for k in COST_FIELDS])
    ref=float(read(OLD/"quality-reference.json")["mse"])
    masks=tuple(jnp.asarray(v) for v in space.valid)
    def gates(a,tau):
        return tuple(jax.nn.softmax(jnp.where(mask,z/tau,-jnp.inf),axis=-1) for z,mask in zip(a,masks))
    w=checkpoint(START)
    a=tuple(jnp.zeros(mask.shape,jnp.float32) for mask in masks)
    ow=make_optimizer(LEARNING_RATE); oa=optax.adam(.02)
    cap=int(cfg.get("search_updates",640)); state=(w,a,ow.init(w),oa.init(a))
    config=dict(seed=seed,updates=cap,source_sha256=sha(START),baseline=sha(OUT/"secure/official.json"),
                prices=sha(OUT/"new-prices.json"),routes=sha(OUT/"route-check.json"),batch=BATCH)
    cfgfile=folder/"config.json"
    if cfgfile.exists() and read(cfgfile)!=config: raise ValueError("Changed search inputs")
    save(cfgfile,config)
    micro=4
    def loss(w,a,x,t,y,eps,tau):
        p=gates(a,tau)
        fit=jnp.square(forward(w,x,t,y,p)-eps).mean()
        ratios=costs.estimates(p,jnp)/jnp.asarray(costs.budgets)
        return search_loss(fit,ref,ratios,jnp),(fit,ratios)
    grad=jax.value_and_grad(loss,argnums=(0,1),has_aux=True)
    @jax.jit
    def update(state,images,y,key,tau):
        w,a,ws,as_=state; tk,nk=jax.random.split(key)
        lower=1 if len(bb.alpha)==1001 else 0
        t=jax.random.randint(tk,(BATCH,),lower,len(bb.alpha)); eps=jax.random.normal(nk,images.shape)
        sig=jnp.asarray(bb.alpha)[t,None,None,None]
        x=jnp.sqrt(sig)*(images.astype(jnp.float32)/127.5-1)+jnp.sqrt(1-sig)*eps
        def chunk(acc,batch):
            (_,aux),g=grad(w,a,*batch,tau)
            return jax.tree_util.tree_map(jnp.add,acc,g),aux
        chunks=BATCH//micro
        batch=tuple(z.reshape((chunks,micro)+z.shape[1:]) for z in (x,t,y,eps))
        g,info=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,(w,a)),batch)
        dw,da=jax.tree_util.tree_map(lambda z:z/chunks,g)
        dw,ws=ow.update(dw,ws,w); da,as_=oa.update(da,as_,a)
        return (optax.apply_updates(w,dw),optax.apply_updates(a,da),ws,as_),info[0].mean(),info[1].mean(0)
    data=TrainingData(cfg,seed); begin=time.monotonic(); ck=folder/"resume.msgpack"; start=0; past=0.
    if ck.exists(): state,start,past=serialization.from_bytes((state,0,0.),ck.read_bytes())
    key=jax.random.PRNGKey(seed+735193)
    for i in range(int(start),cap):
        x,y=data.batch(i)
        state,mse,ratio=update(state,x,y,jax.random.fold_in(key,i),1.-.6*i/(cap-1))
        if not np.isfinite(np.r_[float(mse),np.asarray(ratio)]).all(): raise FloatingPointError(i)
        seconds=past+time.monotonic()-begin
        if i==0 or (i+1)%16==0:
            write_status(folder,i+1,cap,seconds,phase="joint search",mse=float(mse),ratios=np.asarray(ratio).tolist())
        if (i+1)%32==0: atomic_state(ck,(state,i+1,seconds))
    logits=tuple(np.asarray(v) for v in state[1])
    np.savez(folder/"architecture-scores.npz",**dict(zip(GROUPS,logits)))
    codes=costs.project(logits,space.valid)
    space.validate(codes)
    save(folder/"result.json",dict(**config,predicted_feasible=bool(np.all(costs.discrete(codes)<=costs.budgets*(1+1e-6))),
            projection=costs.projection,codes=[c.tolist() for c in codes],estimated=costs.discrete(codes).tolist()))


if __name__=="__main__":
    if (OUT / "queue" / f"retire-controller-{os.getppid()}.json").is_file():
        print("Controller retired at the task boundary; no training updates were performed.",flush=True)
        raise SystemExit(75)
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["official","search","pilot","selected"])
    p.add_argument("ident")
    p.add_argument("--arm",choices=['uniform','location','timestep'])
    a=p.parse_args()
    if a.task=="search": search(int(a.ident))
    else: fit(a.task,a.ident,a.arm)
