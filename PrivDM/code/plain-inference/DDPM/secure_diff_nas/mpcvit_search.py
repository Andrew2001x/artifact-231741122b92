"""One-level differentiable layer-by-timestep NAS, followed by discrete distillation."""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .all_approx import GRID, PREV, TRAIN_STATES, cfg_data, checkpoint, indices, save_checkpoint, write_npz
from .io import read, save, sha, table
from .model import Routes, noise
from .mpcvit_config import KEY_WEIGHT, SEEDS, TIME_WEIGHT
from .mpcvit_offline_cost import FIELDS, MODEL_FILE, VERSION, model_changes
from .mpcvit_space import OfflineCost, OUT, PREVIOUS, TIMES, VALID, codes, control, harden, options, policy_steps, route_id
from .operators import NORM, RECIP, SILU
from .site_search import BATCH, Network, START, atomic_bytes, load_states
from .site_space import AUDIT, EXPS, measured

UPDATES, REFIT = 640, 600


class MixedRoutes(Routes):
    def silu(self,module,x,label):
        self.observe(module,label,x,"silu")
        p=self.code(module,0,label)
        return sum(p[i]*self.ops.scalar(x,self.specs[k]) for i,k in enumerate(SILU))

    def norm_gain(self,module,variance):
        p=self.code(module,3,"groupnorm")
        return sum(p[i]*self.ops.table(variance,self.specs[k]) for i,k in enumerate(NORM))

    def attention(self,module,x):
        self.observe(module,"softmax",x,"softmax",x.shape[-1])
        pe=self.code(module,1,"softmax")
        pr=self.code(module,2,"softmax")
        shifted=x-jnp.max(x,axis=-1,keepdims=True)
        e=sum(pe[i]*self.ops.scalar(shifted,self.specs[k]) for i,k in enumerate(EXPS))
        d=jnp.sum(e,axis=-1,keepdims=True)
        b=x.shape[-1]
        gains=[self.ops.table(d,self.specs[f"{k}_{b}"]) for k in RECIP]
        correction=pr[RECIP.index("r_residual")]*jnp.maximum(1-d*gains[RECIP.index("r_residual")],0)/b
        return e*sum(pr[i]*v for i,v in enumerate(gains))+correction


def gates(alpha,tau):
    return jax.nn.softmax(jnp.where(jnp.asarray(VALID),alpha/tau,-jnp.inf),axis=-1)


def status(folder,phase,step,total,**other):
    save(folder/"status.json",dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),phase=phase,step=int(step),total=total,**other))


def source_weights():
    if sha(START["checkpoint"])!=START["checkpoint_sha256"]: raise ValueError("Initial model changed")
    return checkpoint(START["checkpoint"])


def route_checks(net,hard,w,states,y,pairs,cost,folder):
    rng=np.random.default_rng(3145)
    a=[row.tolist() for row in rng.integers(0,[3]*35+[4]*2+[8]+[3]*25,size=(5,63))]
    c=codes(a,pairs); hot=np.eye(4,dtype=np.float32)[c]
    # Time-dependent hard switching and the soft graph must agree for one-hot gates.
    x=states[:1,0]
    candidate=np.asarray(net.forward(w,x,y[:1],hot))
    discrete=np.asarray(hard.forward(w,x,y[:1],c))
    error=float(np.max(np.abs(candidate-discrete)))
    if not np.isfinite(error) or error>.003: raise ValueError(("one-hot routing",error))
    if not np.array_equal(harden(hot,pairs),a): raise ValueError("Hardened schedule changed")
    audit=read(AUDIT)["sites"]; records=cost.model["operator_prices"]
    ref=control(pairs)[0]
    reference=measured(ref,pairs,records,audit,FIELDS)
    raw=sum((measured(row,pairs,records,audit,FIELDS)-reference)/len(TIMES) for row in a)
    expected=cost.anchor+model_changes(raw,cost.coefficients)
    actual=cost.discrete(a,pairs)
    if (not np.isclose(actual["offline_s"],expected[0],atol=1e-8,rtol=0)
            or (actual["key_B"],actual["comm_B"])!=tuple(expected[1:])):
        raise ValueError("Time-dependent offline cost mismatch")
    uniform_hot=np.eye(4)[codes(control(pairs),pairs)]
    uniform_penalty,_=cost.penalty(uniform_hot,np)
    logits=jnp.zeros((len(TIMES),64,4))
    penalty,grad=jax.value_and_grad(lambda g:cost.penalty(gates(g,1.),jnp)[0])(logits)
    grad_norm=float(optax.global_norm(grad))
    if uniform_penalty!=0. or not np.isfinite(grad_norm) or (float(penalty)>0 and grad_norm==0):
        raise ValueError("Offline penalty is inconsistent with its budgets or has no gate gradient")
    save(folder/"checks.json",dict(max_abs_onehot=error,independent_cost_agrees=True,
         uniform_penalty=float(uniform_penalty),initial_equal_gate_penalty=float(penalty),cost_gate_grad_norm=grad_norm,
         cost_model_sha256=sha(MODEL_FILE),distinct_timesteps=len(set(map(tuple,a)))))


def search(rank, updates=UPDATES, out=OUT):
    if updates < 2:
        raise ValueError("Temperature annealing requires at least two updates")
    folder=out/f"search{rank}"; folder.mkdir(parents=True,exist_ok=True)
    if list(GRID)!=list(TIMES) or list(PREV)!=[601,401,201,1,0]: raise ValueError("Five-step grid mismatch")
    pairs=read(PREVIOUS/"space.json")["pairs"]
    cost=OfflineCost(pairs)
    signature=dict(objective=VERSION,cost_model_sha256=sha(MODEL_FILE),time_weight=TIME_WEIGHT,
                   key_weight=KEY_WEIGHT,seed=SEEDS[rank],updates=updates,batch=BATCH)
    record=folder/"search-config.json"
    if record.exists():
        if read(record)!=signature: raise ValueError(f"Search checkpoint objective differs in {folder}")
    elif any((folder/name).exists() for name in ("resume.msgpack","architecture.json")):
        raise ValueError(f"Unversioned search checkpoint in {folder}")
    else:
        save(record,signature)
    if (folder/"architecture.json").is_file(): return
    states,y,ids=load_states(TRAIN_STATES)
    valid,_=indices(cfg_data(),"validation")
    if np.intersect1d(valid,ids).size: raise ValueError("Training-validation overlap")
    status(folder,"compile and check",0,updates)
    net=Network(route_type=MixedRoutes,per_step=True); hard=Network(per_step=True)
    w=source_weights()
    refcodes=codes(control(pairs),pairs)
    if not (folder/"checks.json").is_file(): route_checks(net,hard,w,states,y,pairs,cost,folder)
    norm=float(hard.loss(w,states[:BATCH],y[:BATCH],refcodes))
    if not np.isfinite(norm) or norm<=0: raise ValueError("Invalid reference denoising loss")
    alpha=np.random.default_rng(SEEDS[rank]).normal(0,.025,(5,64,4)).astype(np.float32)
    np.put_along_axis(alpha,refcodes[...,None],np.take_along_axis(alpha,refcodes[...,None],axis=-1)+1.,axis=-1)
    alpha=jnp.asarray(alpha); optw=net.optimizer; opta=optax.adam(.02)
    sw=optw.init(w); sa=opta.init(alpha); start=0
    ck=folder/"resume.msgpack"
    if ck.exists(): w,sw,alpha,sa,start=serialization.from_bytes((w,sw,alpha,sa,0),ck.read_bytes())
    @jax.jit
    def train(w,sw,alpha,sa,st,labels,tau):
        def objective(weights,logits):
            prob=gates(logits,tau)
            loss=net.loss(weights,st,labels,prob)
            penalty,ratios=cost.penalty(prob,jnp)
            return loss/norm+penalty,(loss,ratios)
        (total,(loss,ratios)),(gw,ga)=jax.value_and_grad(objective,argnums=(0,1),has_aux=True)(w,alpha)
        dw,sw=optw.update(gw,sw,w); da,sa=opta.update(ga,sa,alpha)
        return optax.apply_updates(w,dw),sw,optax.apply_updates(alpha,da),sa,jnp.array([total,loss,*ratios,optax.global_norm(ga)])
    tick=time.monotonic(); last_step=int(start)
    for i in range(int(start),updates):
        rng=np.random.default_rng(np.random.SeedSequence([SEEDS[rank],i]))
        batch=rng.integers(len(y),size=BATCH); tau=1.-.6*i/(updates-1)
        w,sw,alpha,sa,log=train(w,sw,alpha,sa,states[batch],y[batch],tau)
        metrics=np.asarray(log)
        if not np.isfinite(metrics).all(): raise FloatingPointError((rank,i,metrics))
        if i==0 or (i+1)%16==0 or i+1==updates:
            now=time.monotonic(); seconds=(now-tick)/(i+1-last_step)
            status(folder,"joint search",i+1,updates,seconds_per_update=seconds,loss=float(metrics[1]),
                   offline_time_ratio=float(metrics[2]),key_ratio=float(metrics[3]),
                   gate_grad_norm=float(metrics[4]),temperature=tau)
            print("joint",i+1,"s/update",round(seconds,3),"loss",float(metrics[1]),"gate grad",float(metrics[4]),flush=True)
            last_step=i+1;tick=now
        if (i+1)%32==0: atomic_bytes(ck,serialization.to_bytes((w,sw,alpha,sa,i+1)))
    p=np.asarray(gates(alpha,.4)); actions=harden(p,pairs); c=codes(actions,pairs)
    key=route_id(actions); estimate=cost.discrete(actions,pairs)
    rows=[]
    for t,step in enumerate(TIMES):
        for i,(site,family,choices) in enumerate(options()):
            rows.append(dict(timestep=step,site=site,family=family,choice=choices[c[t,i]],
                probability=float(p[t,i,c[t,i]]),candidate_probabilities={k:float(p[t,i,j]) for j,k in enumerate(choices)}))
    table(folder/"choices.csv",rows)
    write_npz(folder/"gates.npz",logits=np.asarray(alpha),probabilities=p)
    save(folder/"architecture.json",dict(id=key,actions=actions,source=f"search{rank}",seed=SEEDS[rank],
         updates=updates,teacher_loss_scale=norm,objective=VERSION,cost_model_sha256=signature["cost_model_sha256"],
         estimated_offline_s=estimate["offline_s"],estimated_key_B=estimate["key_B"],estimated_comm_B=estimate["comm_B"],
         time_varying_sites=int(np.sum(np.any(c!=c[:1],axis=0))),changed_slots_vs_uniform=int(np.sum(c!=refcodes)),
         reciprocal_rows_adjusted=int(np.any(c[:,37:39]!=p[:,37:39].argmax(-1),axis=1).sum())))
    status(folder,"discretized",updates,updates,id=key)


def refit(source):
    import fcntl
    pairs=read(PREVIOUS/"space.json")["pairs"]
    a=control(pairs) if source=="uniform" else read(OUT/source/"architecture.json")["actions"]
    key=route_id(a); folder=OUT/"refits"/key; folder.mkdir(parents=True,exist_ok=True)
    with (folder/"refit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _refit(folder,key,a,pairs)
    print(key,flush=True)


def _refit(folder,key,a,pairs):
    if (folder/"candidate.json").is_file() and (folder/"validation.npz").is_file(): return
    c=codes(a,pairs); net=Network(per_step=True); w=source_weights()
    states,y,_=load_states(TRAIN_STATES); sw=net.optimizer.init(w); start=0
    ck=folder/"resume.msgpack"
    if ck.exists(): w,sw,start=serialization.from_bytes((w,sw,0),ck.read_bytes())
    status(folder,"discrete refit",start,REFIT); begin=time.monotonic()
    for i in range(int(start),REFIT):
        batch=np.random.default_rng(np.random.SeedSequence([735193,i])).integers(len(y),size=BATCH)
        w,sw,loss=net.train(w,sw,states[batch],y[batch],c)
        val=float(loss)
        if not np.isfinite(val): raise FloatingPointError((key,i,val))
        if (i+1)%40==0:
            atomic_bytes(ck,serialization.to_bytes((w,sw,i+1)))
            status(folder,"discrete refit",i+1,REFIT,loss=val,elapsed=time.monotonic()-begin)
    dest=folder/"checkpoint.npz"; save_checkpoint(dest,w)
    ids,labels=indices(cfg_data(),"validation"); images=[]
    for off in range(0,len(ids),16):
        ii,yy=ids[off:off+16],labels[off:off+16]
        nx=noise(343,ii); last=np.asarray(net.forward(w,nx,yy,c))[:,-1,:,:,0]
        if not np.isfinite(last).all(): raise ValueError("Nonfinite validation image")
        images.append(np.clip((last+1)*.5,0,1))
    write_npz(folder/"validation.npz",images=np.concatenate(images),labels=labels,reference_indices=ids,
              seed=343,timesteps=GRID,previous_timesteps=PREV)
    save(folder/"candidate.json",dict(id=key,actions=a,policy_steps=policy_steps(a,pairs),checkpoint=str(dest),
         checkpoint_sha256=sha(dest),width=32,depth=1,drop=START["drop"],updates=REFIT,seed=735193))
    status(folder,"validation generated",REFIT,REFIT)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("task",choices=["search","refit","check"]); parser.add_argument("argument")
    args=parser.parse_args()
    if args.task=="refit": refit(args.argument)
    elif args.task=="check": search(int(args.argument),updates=2,out=OUT/"smoke")
    else: search(int(args.argument))
