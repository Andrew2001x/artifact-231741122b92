"""Single-path, five-step, site-wise architecture search on a fixed shallow U-Net."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .all_approx import GRID, PREV, TRAIN_STATES, cfg_data, checkpoint, generate, indices, save_checkpoint
from .model import Backbone, Routes
from .operators import Arithmetic
from .search import Sampler
from .io import read, save, sha
from .site_space import AUDIT, EXPS, FROZEN, GROUPS, OUT, UNIFORMS, decode, measured, policies, slots, uniform

WARM, UPDATES, REFIT = 128, 640, 600
BATCH, ARCH_BATCH = 8, 8
SEEDS=(42901,42902)
START=read(FROZEN)["model"]
VALID_ACTIONS=np.arange(8)[None,:]<GROUPS[:,None]


def atomic_bytes(path,data):
    tmp=path.with_suffix(".writing")
    tmp.write_bytes(data)
    tmp.replace(path)


def action_id(a):
    return hashlib.sha256(np.asarray(a,dtype=np.uint8).tobytes()).hexdigest()[:16]


def probabilities(logits):
    shifted=np.where(VALID_ACTIONS,logits,-np.inf)
    prob=np.exp(shifted-shifted.max(axis=1,keepdims=True))
    return prob/prob.sum(axis=1,keepdims=True)


def sample_actions(rng,prob):
    return np.minimum((rng.random((len(GROUPS),1))>=prob.cumsum(1)).sum(1),GROUPS-1).astype(np.int32)


def load_states(path):
    with np.load(path,allow_pickle=False) as f:
        return f["states"],f["labels"].astype(np.int32),f["ids"]


class Network:
    def __init__(self,static=None,*,route_type=Routes,per_step=False):
        bb=Backbone(cfg_data())
        coeff=read("results/operator_coefficients.json"); coeff["e_pow4"]={"kind":"pow4"}
        dynamic=static is None
        routes=route_type(coeff,{} if dynamic else static,drop=START["drop"],
                      dynamic=dynamic,site_slots=slots() if dynamic else None,exp_choices=EXPS)
        routes.ops=Arithmetic(jnp,parallel_lookup=True)
        self.net=bb.model(routes,{"base_channels":32,"num_res_blocks":1})
        self.routes=routes; self.alpha=bb.alpha
        grid=(jnp.asarray(GRID),jnp.asarray(bb.alpha[GRID]),jnp.asarray(bb.alpha[PREV]))
        def forward(w,z,y,codes):
            def step(x,params):
                t,a,prev=params[:3]
                old=routes.codes
                routes.codes=params[3] if per_step else codes
                try:
                    eps=self.net.apply({"params":w},x,jnp.full(y.shape,t,jnp.int32),y)
                finally:
                    routes.codes=old
                out,_=Sampler._ddim(x,eps,a,prev)
                return out,out
            inputs=(*grid,codes) if per_step else grid
            _,tr=jax.lax.scan(jax.checkpoint(step),z,inputs)
            return jnp.swapaxes(tr,0,1)
        def loss(w,states,y,codes):
            pred=forward(w,states[:,0],y,codes)
            return (jnp.mean((pred-states[:,1:])**2)
                    + jnp.mean(jnp.abs(pred[:,-1]-states[:,-1])))
        self.loss=jax.jit(loss)
        self.forward=jax.jit(forward)
        self.optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-5,weight_decay=1e-5))
        @jax.jit
        def train(w,st,batch,labels,codes):
            val,grad=jax.value_and_grad(loss)(w,batch,labels,codes)
            change,st=self.optimizer.update(grad,st,w)
            return optax.apply_updates(w,change),st,val
        self.train=train


class Cost:
    def __init__(self,pairs):
        self.pairs=pairs; self.sites=read(AUDIT)["sites"]
        self.cost=read(OUT/"cost-table.json")
        self.reference=measured(uniform("uniform",pairs),pairs,self.cost,self.sites)
        old=read("results/all_approx/secure_summary.json")["AllApprox5"]
        self.full=np.array([old["keys_GiB"]*2**30,old["traffic_MiB"]*2**20])
    def ratios(self,a):
        delta=measured(a,self.pairs,self.cost,self.sites)-self.reference
        return 1+delta/self.full


def progress(path,**data):
    save(path/"status.json",dict(updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**data))


def train_search(rank):
    path=OUT/f"search{rank}"; path.mkdir(exist_ok=True)
    if (path/"shortlist.json").exists(): return
    pairs=read(OUT/"space.json")["pairs"]
    train,y,train_ids=load_states(TRAIN_STATES)
    arch,ay,arch_ids=load_states(OUT/"arch-teacher.npz")
    valid,_=indices(cfg_data(),"validation")
    if np.intersect1d(train_ids,arch_ids).size or np.intersect1d(valid,np.r_[train_ids,arch_ids]).size:
        raise ValueError("Training, architecture selection and validation must be disjoint")
    n=len(arch)-128; assert n>0
    net=Network(); w=checkpoint(START["checkpoint"])
    if sha(START["checkpoint"])!=START["checkpoint_sha256"]: raise ValueError("Initialization mismatch")
    opt=net.optimizer.init(w)
    logits=np.zeros((len(GROUPS),8),np.float64)
    counter=0; moving=.1
    state=path/"resume.msgpack"
    if state.exists():
        w,opt,logits,counter,moving=serialization.from_bytes((w,opt,logits,counter,moving),state.read_bytes())
    reference=uniform("uniform",pairs); refcode=decode(reference,pairs)
    cost=None
    begin=time.monotonic()
    progress(path,phase="compiling or resuming",step=int(counter),target=UPDATES)
    if not (path/"equivalence.json").is_file():
        baseline=Network(policies(reference,pairs))
        ref=baseline.forward(w,arch[:1,0],ay[:1],refcode)
        actual=net.forward(w,arch[:1,0],ay[:1],refcode)
        delta=float(jnp.max(jnp.abs(actual-ref)))
        if not np.isfinite(delta) or delta>0.002: raise ValueError(f"static/dynamic route error {delta}")
        save(path/"equivalence.json",dict(max_abs=delta,steps=5,route="uniform"))
        del baseline
    for i in range(int(counter),UPDATES):
        rng=np.random.default_rng(np.random.SeedSequence([SEEDS[rank],i]))
        soft=probabilities(logits)
        prob=soft if i<WARM else .9*soft+.1*VALID_ACTIONS/GROUPS[:,None]
        a=sample_actions(rng,prob); ids=rng.integers(len(train),size=BATCH)
        w,opt,l=net.train(w,opt,train[ids],y[ids],decode(a,pairs))
        training=float(l)
        if not np.isfinite(training): raise FloatingPointError((rank,i,training))
        if i>=WARM:
            if cost is None:
                while not (OUT/"cost-table.json").is_file():
                    progress(path,phase="waiting for authenticated cost table",step=i,target=UPDATES)
                    time.sleep(10)
                cost=Cost(pairs)
            b=sample_actions(rng,prob); idx=rng.integers(n,size=ARCH_BATCH)
            values=[float(net.loss(w,arch[idx],ay[idx],decode(c,pairs))) for c in (a,b,reference)]
            ratios=[cost.ratios(c) for c in (a,b)]
            scores=[v/max(values[2],1e-6)+.15*rr.sum() for v,rr in zip(values[:2],ratios)]
            diff=scores[1]-scores[0]
            if not np.isfinite(scores).all(): raise FloatingPointError((rank,i,scores))
            moving=.97*moving+.03*abs(diff)
            # REINFORCE with the other independent draw as a common-batch baseline.
            for choice,sign in ((a,1.),(b,-1.)):
                grad=-soft.copy(); grad[np.arange(len(a)),choice]+=1.
                mix=.9*soft[np.arange(len(a)),choice]/prob[np.arange(len(a)),choice]
                logits+=.04*sign*np.clip(diff/max(.01,moving),-3.,3.)*grad*mix[:,None]/2
            logits-=np.where(VALID_ACTIONS,logits,0).sum(axis=1,keepdims=True)/GROUPS[:,None]
            if (i+1)%8==0:
                with (path/"draws.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=i+1,actions=[a.tolist(),b.tolist()],scores=scores,
                                           teacher_loss=values,cost_ratios=[r.tolist() for r in ratios]))+"\n")
        if i==0 or (i+1)%16==0:
            atomic_bytes(state,serialization.to_bytes((w,opt,logits,i+1,moving)))
            progress(path,phase="warmup" if i<WARM else "search",step=i+1,target=UPDATES,
                     loss=training,elapsed_s=time.monotonic()-begin,seed=SEEDS[rank])
            print("step",i+1,"loss",round(training,5),"elapsed",round(time.monotonic()-begin,1),flush=True)
    if cost is None: cost=Cost(pairs)
    soft=probabilities(logits); rng=np.random.default_rng(SEEDS[rank]+10009)
    candidates={action_id(c):list(map(int,c)) for c in [soft.argmax(1),*[sample_actions(rng,soft) for _ in range(20)]]}
    records=[json.loads(line) for line in (path/"draws.jsonl").read_text().splitlines()]
    sampled=sorted((score,tuple(a)) for row in records for score,a in zip(row["scores"],row["actions"]))
    for _,action in sampled[:8]: candidates[action_id(action)]=list(action)
    for name in UNIFORMS:
        u=uniform(name,pairs); candidates[action_id(u)]=u
    def holdout(action):
        c=decode(action,pairs)
        return float(np.mean([float(net.loss(w,arch[k:k+ARCH_BATCH],ay[k:k+ARCH_BATCH],c))
                              for k in range(n,len(arch),ARCH_BATCH)]))
    base=holdout(reference); ranking=[]
    for action in candidates.values():
        ratio=cost.ratios(action); err=holdout(action)
        ranking.append(dict(id=action_id(action),action=action,error=err,ratios=ratio.tolist(),
                            score=err/max(base,1e-6)+.15*ratio.sum()))
    ranking.sort(key=lambda v:(v["score"],v["id"]))
    controls={action_id(uniform(name,pairs)) for name in UNIFORMS}
    finalists=[r for r in ranking if r["id"] not in controls][:2]
    if len(finalists)!=2: raise ValueError("No two distinct NAS candidates")
    save(path/"shortlist.json",dict(seed=SEEDS[rank],ranking=ranking,finalists=finalists,
                                  architecture_validation=128,probabilities=soft.tolist()))
    progress(path,phase="shortlisted",step=UPDATES,target=UPDATES)


def refit(entry):
    import fcntl
    folder=OUT/"refits"/entry["id"]; folder.mkdir(parents=True,exist_ok=True)
    with (folder/"refit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _refit(entry)


def _refit(entry):
    path=OUT/"refits"/entry["id"]; path.mkdir(parents=True,exist_ok=True)
    if (path/"validation.npz").is_file() and (path/"candidate.json").is_file(): return
    pairs=read(OUT/"space.json")["pairs"]; action=entry["action"]
    policy=policies(action,pairs); codes=decode(action,pairs)
    net=Network(policy)
    w=checkpoint(START["checkpoint"]); opt=net.optimizer.init(w)
    states,labels,_=load_states(TRAIN_STATES)
    resume=path/"resume.msgpack"; count=0
    if resume.exists(): w,opt,count=serialization.from_bytes((w,opt,count),resume.read_bytes())
    for i in range(int(count),REFIT):
        rng=np.random.default_rng(np.random.SeedSequence([735193,i]))
        idx=rng.integers(len(states),size=BATCH)
        w,opt,l=net.train(w,opt,states[idx],labels[idx],codes)
        loss=float(l)
        if not np.isfinite(loss): raise FloatingPointError((entry["id"],i,loss))
        if (i+1)%40==0:
            atomic_bytes(resume,serialization.to_bytes((w,opt,i+1)))
            progress(path,phase="refit",step=i+1,target=REFIT,loss=loss)
    dest=path/"checkpoint.npz"
    save_checkpoint(dest,w)
    ids,y=indices(cfg_data(),"validation")
    tmp=path/"validation.building.npz"
    generate(net.net,w,net.alpha,ids,y,343,tmp,batch=16)
    tmp.replace(path/"validation.npz")
    save(path/"candidate.json",dict(**entry,policy=policy,checkpoint=str(dest),checkpoint_sha256=sha(dest),
                                  width=32,depth=1,drop=START["drop"],updates=REFIT,seed=735193))
    progress(path,phase="ready for scoring",step=REFIT,target=REFIT)


def roster():
    pairs=read(OUT/"space.json")["pairs"]
    entries={}
    for name in UNIFORMS:
        a=uniform(name,pairs); key=action_id(a)
        entries[key]=dict(id=key,action=a,sources=[name])
    for rank in range(2):
        for item in read(OUT/f"search{rank}/shortlist.json")["finalists"]:
            k=item["id"]
            entry=entries.setdefault(k,dict(id=k,action=item["action"],sources=[]))
            entry["sources"].append("NAS"+str(rank))
    return list(entries.values())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["search","roster","refit","controls"])
    p.add_argument("argument",nargs="?",default="0")
    args=p.parse_args()
    if args.phase=="search": train_search(int(args.argument))
    elif args.phase=="roster": save(OUT/"roster.json",roster())
    elif args.phase=="controls":
        pairs=read(OUT/"space.json")["pairs"]
        for name in list(UNIFORMS)[int(args.argument)::2]:
            if (OUT/"cost-table.json").exists(): break
            a=uniform(name,pairs)
            refit(dict(id=action_id(a),action=a,sources=[name]))
    else: refit(next(v for v in read(OUT/"roster.json") if v["id"]==args.argument))
