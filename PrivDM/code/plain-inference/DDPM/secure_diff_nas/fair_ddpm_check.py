"""Check full-network function routes and estimate timings on actual DDPM batches."""
import argparse
from unittest.mock import patch
import time

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .all_approx import cfg_data
from .fair_ddpm_routes import official_functions, predictor, time_rows
from .fair_ddpm_space import Layout, OUT
from .fair_ddpm_train import TrainingData, training_step
from .io import save
from .model import Backbone


def trial_policy(l):
    rng=np.random.default_rng(91973)
    return np.stack([rng.integers(0,l.valid.sum(1)) for _ in range(5)])


@jax.default_matmul_precision("highest")
def check():
    cfg=cfg_data(); bb=Backbone(cfg); l=Layout(); codes=trial_policy(l)
    x=jax.random.normal(jax.random.PRNGKey(77),(3,28,28,1))
    t=jnp.array([999,501,0]); y=jnp.array([2,3,7]); w=bb.weights
    assert np.array_equal(time_rows(t),[0,1,4])
    hard=predictor(bb,"selected",codes)
    soft=predictor(bb,"search")
    h=np.asarray(jax.jit(hard)(w,x,t,y))
    q=np.asarray(jax.jit(soft)(w,x,t,y,jnp.asarray(np.eye(4,dtype=np.float32)[codes])))
    single=jax.jit(hard)
    one=np.concatenate([np.asarray(single(w,x[i:i+1],t[i:i+1],y[i:i+1])) for i in range(len(t))])
    real=predictor(bb,"official")
    ours=np.asarray(jax.jit(real)(w,x,t,y))
    act,sm=official_functions()
    with patch.object(nn,"silu",act),patch.object(nn,"softmax",sm):
        original=bb.original(**{**bb.args,"activation":act})
        expected=np.asarray(jax.jit(lambda ww,xx,tt,yy:original.apply({"params":ww},xx,tt,yy))(w,x,t,y))
    errs={k:float(np.max(np.abs(v))) for k,v in
          (("hard_onehot",h-q),("mixed_batch_single",h-one),("official_sampling",ours-expected))}
    for key,err in errs.items():
        if not np.isfinite(err) or err>.003: raise ValueError((key,err))
    record=dict(**errs,positions=106,steps=5,matmul_precision="highest",
                devices=[str(d) for d in jax.devices()])
    save(OUT/("forward-check-"+jax.default_backend()+".json"),record)
    save(OUT/"forward-check.json",record)
    print(errs,flush=True)


def bench(role,shared=False):
    cfg=cfg_data(); bb=Backbone(cfg); l=Layout()
    fn=predictor(bb,role,trial_policy(l) if role=="selected" else None)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-4,weight_decay=1e-4))
    w=bb.weights; state=opt.init(w); ema=w
    micro=16 if role=="selected" else 32
    step=training_step(fn,jnp.asarray(bb.alpha),micro,opt)
    data=TrainingData(cfg,3157)
    times=[]
    for i in range(17):
        x,y=data.batch(i); begin=time.monotonic()
        w,state,ema,loss=step(w,state,ema,x,y,jax.random.PRNGKey(i))
        if not np.isfinite(float(loss)): raise FloatingPointError(role)
        times.append(time.monotonic()-begin)
    suffix="-shared" if shared else ""
    save(OUT/f"timing-{role}{suffix}.json",dict(role=role,batch=128,micro=micro,concurrent_native_job=shared,compile_first_s=times[0],
             median_s=float(np.median(times[1:])),ticks=times[1:],note="selected uses a timing-only nonuniform table"))
    print(role,np.median(times[1:]),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("task");ap.add_argument("--shared",action="store_true");a=ap.parse_args()
    if a.task=="check": check()
    else: bench(a.task,a.shared)
