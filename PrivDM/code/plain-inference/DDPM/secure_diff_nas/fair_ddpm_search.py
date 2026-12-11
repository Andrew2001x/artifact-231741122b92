"""Joint full-network noise-prediction training and five-step function search."""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.traverse_util import flatten_dict

from .all_approx import cfg_data, checkpoint, save_checkpoint
from .fair_ddpm_routes import predictor
from .fair_ddpm_denoise import fixed_denoising_mse
from .fair_ddpm_objective import (BUDGET_FRACTIONS, COST_BASELINE, COST_CALIBRATION, COST_FIELDS, OBJECTIVE_VERSION, PENALTY_STRENGTH, PENALTY_WEIGHTS,
                                  REFERENCE_MSE_VERSION, search_loss)
from .fair_ddpm_space import FAMILIES, Layout, OPTIONS, OUT, SearchCost, TIMES
from .fair_ddpm_train import BATCH, EMA, LEARNING_RATE, SEARCH_SEEDS, TrainingData, atomic_state, write_status
from .io import mnist, read, save, sha, table
from .model import Backbone, Routes, noise, schedule
from .operators import Arithmetic
from .search import Sampler

DEV=OUT/"native-3341/weights.npz"
UPDATES=640


def quality_reference():
    ref=fixed_denoising_mse(DEV,"native",None,"calibration",730517,730518)
    if ref["mse"]<=0: raise ValueError("The loss normalizer must be positive")
    save(OUT/"quality-reference.json",dict(version=REFERENCE_MSE_VERSION,model="native-3341 EMA",**ref))
    print("Fixed development reference MSE",ref["mse"],ref["images"],flush=True)


def calibrate(preflight=False):
    layout=Layout(); cfg=cfg_data(); bb=Backbone(cfg)
    w=bb.weights if preflight else checkpoint(DEV)
    coeff=read("results/operator_coefficients.json"); coeff["e_pow4"]={"kind":"pow4"}
    routes=Routes(coeff,layout.policies(layout.uniform)[0],capture=True)
    routes.ops=Arithmetic(jnp,parallel_lookup=True)
    net=bb.model(routes)
    @jax.jit
    def predict_step(x,y,t,a,ap):
        pred,tr=net.apply({"params":w},x,jnp.full(y.shape,t,jnp.int32),y,mutable=["profile"])
        values={"/".join(k):v[0] for k,v in flatten_dict(tr["profile"]).items()}
        return Sampler._ddim(x,pred,a,ap)[0],tuple(values[k] for k in layout.attention)
    with np.load("results/split_indices.npz") as splits:
        ids=splits["calibration"]
        assert all(not np.intersect1d(ids,splits[k]).size for k in ("pilot","classifier_train","validation"))
    if preflight: ids=ids[:16]
    _,labels=mnist(cfg["asset_dir"])
    errors=np.zeros((5,6,4,3)); counts=np.zeros((5,6)); ref=Arithmetic()
    for offset in range(0,len(ids),16):
        ii=ids[offset:offset+16]; y=jnp.asarray(labels[ii],jnp.int32); x=noise(74213,ii)
        for ti,(t,prev) in enumerate(zip(*schedule(5))):
            x,capture=predict_step(x,y,t,bb.alpha[t],bb.alpha[prev])
            for s,rows in enumerate(capture):
                raw=np.asarray(rows); counts[ti,s]+=len(raw)
                for ie,exp in enumerate(OPTIONS[1]):
                    for ir,recip in enumerate(OPTIONS[2]):
                        out=ref.softmax(raw,coeff,exp,recip)
                        errors[ti,s,ie,ir]+=np.abs(out.sum(-1)-1).sum()
    errors/=counts[:,:,None,None]
    if not np.isfinite(errors).all(): raise ValueError("Nonfinite calibration")
    uniform_error=errors[:,:,OPTIONS[1].index("e_pow4"),OPTIONS[2].index("r_secant")]
    tolerance=np.maximum(float(cfg["max_row_sum_error"]),uniform_error)
    allowed=errors<=tolerance[:,:,None,None]
    assert set(routes.events)==set(layout.events)
    path=OUT/("preflight-calibration.json" if preflight else "space.json")
    save(path,dict(preflight=preflight,checkpoint_sha256=cfg["release_sha256"] if preflight else sha(DEV),rows=layout.rows,
        calibration_images=len(ids),grid=TIMES,nominal_tolerance=float(cfg["max_row_sum_error"]),
        tolerance=tolerance.tolist(),uniform_error=uniform_error.tolist(),
        measured_rows=counts.tolist(),mean_row_sum_error=errors.tolist(),allowed=allowed.tolist()))


def harden(p,valid):
    out=p.argmax(-1)
    for t in range(5):
        for s in range(6):
            joint=p[t,53+s,:4,None]*p[t,59+s,None,:3]
            legal=np.where(valid[t,s],joint,-1)
            e,r=np.unravel_index(legal.argmax(),legal.shape)
            out[t,53+s],out[t,59+s]=e,r
    return out


def search(rank,steps=UPDATES,folder=None,dev=DEV,timing=False):
    seed=SEARCH_SEEDS[rank]; folder=folder or OUT/f"search-{rank}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"done.json").exists():
        previous=read(folder/"done.json")
        if not timing and previous.get("objective_version")!=OBJECTIVE_VERSION:
            raise ValueError("Previous search has a different objective")
        return
    begin=time.monotonic(); cfg=cfg_data(); bb=Backbone(cfg)
    w=bb.weights if timing else checkpoint(dev); ema=w
    layout=Layout(); cost=None if timing else SearchCost(layout)
    if not timing and folder.resolve()==(OUT/f"search-{rank}").resolve():
        if cost.preflight_only or len(set(cost.official_receipts))!=3:
            raise ValueError("Formal search requires three fresh five-step FSSDM budget receipts")
    ref=None if timing else read(OUT/"quality-reference.json")
    # The original reference was labelled with the v1 cost objective. Its data and MSE are budget-independent.
    if ref and (ref["checkpoint_sha256"]!=sha(dev) or ref["version"] not in (REFERENCE_MSE_VERSION,"five-step-four-budget-v1")
                or ref["split_sha256"]!=sha("results/split_indices.npz") or ref["split"]!="calibration" or ref["images"]!=512
                or not np.isfinite(ref["mse"]) or ref["mse"]<=0):
        raise ValueError("Quality reference does not match the common development model")
    reference_mse=1. if timing else ref["mse"]
    allowed=np.ones((5,6,4,3),bool) if timing else np.asarray(read(OUT/"space.json")["allowed"],bool)
    valid=np.broadcast_to(layout.valid,(5,106,4)).copy()
    valid[:,53:59]&=allowed.any(-1)
    valid[:,59:65,:3]&=allowed.any(-2)
    logits=np.random.default_rng(seed).normal(0,.025,(5,106,4)).astype(np.float32)
    logits+=np.eye(4,dtype=np.float32)[layout.uniform]
    logits=jnp.asarray(logits)
    def gates(logits,tau):
        return jax.nn.softmax(jnp.where(valid,logits/tau,-jnp.inf),axis=-1)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(LEARNING_RATE,weight_decay=1e-4))
    oa=optax.adam(.02); sw,sa=opt.init(w),oa.init(logits)
    data=TrainingData(cfg,seed); predict=predictor(bb,"search")
    alpha=jnp.asarray(bb.alpha); micro=8; pieces=BATCH//micro
    config=dict(seed=seed,updates=steps,batch=BATCH,micro=micro,timing_only=timing,
                start_sha256=cfg["release_sha256"] if timing else sha(dev),
                space_sha256=None if timing else sha(OUT/"space.json"),
                cost_sha256=None if timing else sha(OUT/COST_CALIBRATION),cost_baseline=None if timing else COST_BASELINE,
                objective_version=OBJECTIVE_VERSION,cost_fields=COST_FIELDS,penalty_weights=PENALTY_WEIGHTS,
                penalty_strength=PENALTY_STRENGTH,budget_fractions=BUDGET_FRACTIONS,
                denoising_mse_cap=None,
                budgets=None if timing else cost.budgets.tolist(),reference_mse=reference_mse,
                reference_sha256=None if timing else sha(OUT/"quality-reference.json"))
    for key in ("cost_fields","penalty_weights","budget_fractions"):
        config[key]=list(config[key])
    if (folder/"config.json").is_file() and read(folder/"config.json")!=config:
        raise ValueError("Search inputs changed")
    save(folder/"config.json",config)
    @jax.jit
    def update(w,sw,ema,logits,sa,images,y,key,tau):
        tk,nk=jax.random.split(key)
        x=images.astype(jnp.float32)/127.5-1
        eps=jax.random.normal(nk,x.shape); t=jax.random.randint(tk,(BATCH,),0,1000)
        a=alpha[t,None,None,None]; x=jnp.sqrt(a)*x+jnp.sqrt(1-a)*eps
        def loss(ww,aa,x,t,y,eps):
            p=gates(aa,tau)
            ratios=jnp.ones(len(COST_FIELDS)) if timing else cost.ratios(p,jnp)
            fit=jnp.mean(jnp.square(predict(ww,x,t,y,p)-eps))
            return search_loss(fit,reference_mse,ratios,jnp),(fit,ratios)
        grad=jax.value_and_grad(loss,argnums=(0,1),has_aux=True)
        def chunk(carry,items):
            (_,aux),g=grad(w,logits,*items)
            return jax.tree_util.tree_map(jnp.add,carry,g),aux
        batches=tuple(v.reshape((pieces,micro)+v.shape[1:]) for v in (x,t,y,eps))
        gs,aux=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,(w,logits)),batches)
        gw,ga=jax.tree_util.tree_map(lambda v:v/pieces,gs)
        dw,sw=opt.update(gw,sw,w); da,sa=oa.update(ga,sa,logits)
        w=optax.apply_updates(w,dw); logits=optax.apply_updates(logits,da)
        ema=jax.tree_util.tree_map(lambda old,new: EMA*old+(1-EMA)*new,ema,w)
        return w,sw,ema,logits,sa,jnp.array([aux[0].mean(),*aux[1].mean(0),optax.global_norm(ga)])
    ck=folder/"resume.msgpack"; step=0; past=0.; exceeded=np.zeros(len(COST_FIELDS),dtype=np.int64)
    if ck.exists():
        w,sw,ema,logits,sa,step,past,exceeded=serialization.from_bytes(
            (w,sw,ema,logits,sa,0,0.,exceeded),ck.read_bytes())
    write_status(folder,step,steps,past,phase="joint search",objective_version=OBJECTIVE_VERSION)
    key=jax.random.PRNGKey(seed+735193); last=time.monotonic(); prev=step; ticks=[]
    for i in range(step,steps):
        x,y=data.batch(i); tau=1-.6*i/max(1,steps-1)
        single=time.monotonic()
        w,sw,ema,logits,sa,metrics=update(w,sw,ema,logits,sa,x,y,jax.random.fold_in(key,i),tau)
        m=np.asarray(metrics); step=i+1; elapsed=past+time.monotonic()-begin
        ratios=m[1:-1]; exceeded=exceeded+(ratios>1)
        if timing: ticks.append(time.monotonic()-single)
        if not np.isfinite(m).all(): raise FloatingPointError((rank,step,m))
        if step==1 or step%16==0 or step==steps:
            if step<=16 and m[-1]<=0: raise ValueError("No selection gradient")
            now=time.monotonic()
            terms=PENALTY_STRENGTH*np.asarray(PENALTY_WEIGHTS)*np.maximum(ratios-1,0)
            write_status(folder,step,steps,elapsed,phase="joint search",objective_version=OBJECTIVE_VERSION,
                         loss=float(search_loss(m[0],reference_mse,ratios,np)),
                         denoising_mse=float(m[0]),
                         normalized_mse=float(m[0]/reference_mse),budget_ratios=dict(zip(COST_FIELDS,ratios)),
                         penalty_terms=dict(zip(COST_FIELDS,terms)),updates_over_budget=dict(zip(COST_FIELDS,exceeded)),
                         gate_gradient=float(m[-1]),seconds_per_update=(now-last)/(step-prev))
            print(rank,step,m.tolist(),flush=True); prev=step; last=now
        if step%32==0: atomic_state(ck,(w,sw,ema,logits,sa,step,elapsed,exceeded))
    if timing:
        save(folder/"done.json",dict(**config,seconds_per_update=float(np.median(ticks[1:])),
            ticks=ticks,note="timing only on released weights, both gradients; excludes the small cost reduction"))
        return
    p=np.asarray(gates(logits,.4)); codes=harden(p,allowed)
    ratios=cost.ratios(np.eye(4)[codes],np)
    save_checkpoint(folder/"weights.npz",ema)
    rows=[dict(timestep=t,site=site,family=FAMILIES[f],choice=OPTIONS[f][codes[i,j]],
               probability=float(p[i,j,codes[i,j]])) for i,t in enumerate(TIMES) for j,(site,f) in enumerate(layout.rows)]
    table(folder/"choices.csv",rows)
    save(folder/"done.json",dict(**config,codes=codes.tolist(),active_seconds=past+time.monotonic()-begin,
            ratios=ratios.tolist(),updates_over_budget=dict(zip(COST_FIELDS,exceeded)),
            checkpoint_sha256=sha(folder/"weights.npz")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("task",choices=["calibrate","search","timing","preflight-calibration","quality-reference"])
    parser.add_argument("rank",type=int,nargs="?",default=0)
    args=parser.parse_args()
    if args.task=="quality-reference": quality_reference()
    elif args.task=="calibrate": calibrate()
    elif args.task=="preflight-calibration": calibrate(True)
    elif args.task=="timing": search(0,steps=9,folder=OUT/"timing-joint-shared",timing=True)
    else: search(args.rank)
