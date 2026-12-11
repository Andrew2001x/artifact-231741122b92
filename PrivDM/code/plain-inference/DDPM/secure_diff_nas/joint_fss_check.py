"""Calibrate new attention circuits on the same training-only partition and logits as v1."""
import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

from .all_approx import cfg_data, checkpoint, TRAIN_STATES
from .io import mnist, read, save, sha
from .joint_fss_space import CHOICES, OLD, OUT, PAIR, START, Space
from .joint_fss_routes import forward_model, new_attention
from .model import Backbone, Routes, noise, schedule
from .operators import Arithmetic
from .search import Sampler


def main():
    ref=read(OLD/"quality-reference.json")
    teacher=read(TRAIN_STATES.with_suffix(".json"))
    cfg=cfg_data()
    if (ref["checkpoint_sha256"]!=sha(START) or ref["split_sha256"]!=sha("results/split_indices.npz")
            or read(OLD/"native-3341/done.json")["updates"]!=40000
            or teacher["n"]!=32768 or teacher["release"]!=cfg["release_sha256"]
            or teacher["file_sha256"]!=sha(TRAIN_STATES)):
        raise ValueError("Common training inputs changed")
    bb=Backbone(cfg); w=checkpoint(START); space=Space(); shapes=space.base
    specs=read("results/operator_coefficients.json"); specs["e_pow4"]={"kind":"pow4"}
    rt=Routes(specs,shapes.policies(shapes.uniform)[0],capture=True)
    rt.ops=Arithmetic(jnp,parallel_lookup=True)
    net=bb.model(rt)
    @jax.jit
    def step(x,y,t,a,ap):
        out,tr=net.apply({"params":w},x,jnp.full(y.shape,t,jnp.int32),y,mutable=["profile"])
        vals={"/".join(k):v[0] for k,v in flatten_dict(tr["profile"]).items()}
        return Sampler._ddim(x,out,a,ap)[0],tuple(vals[s] for s in shapes.attention)
    @jax.jit
    def quality(rows):
        exact=jax.nn.softmax(rows,axis=-1)
        fn=lambda z:jnp.stack([jnp.abs(z.sum(-1)-1).mean(),z.min(),jnp.square(z-exact).mean()])
        return jnp.stack([fn(new_attention(rows,p,rt.ops,specs)) for p in PAIR[-2:]])
    with np.load("results/split_indices.npz") as data: ids=data["calibration"]
    _,labels=mnist(cfg["asset_dir"])
    errors=np.zeros((5,6,2,3)); errors[...,1]=np.inf
    for start in range(0,len(ids),16):
        q=ids[start:start+16]; x=noise(74213,q); y=jnp.asarray(labels[q],jnp.int32)
        for ti,(t,prev) in enumerate(zip(*schedule(5))):
            x,rows=step(x,y,t,bb.alpha[t],bb.alpha[prev])
            for j,v in enumerate(rows):
                m=np.asarray(quality(v))
                errors[ti,j,:,0]+=m[:,0]*len(q)/len(ids)
                errors[ti,j,:,1]=np.minimum(errors[ti,j,:,1],m[:,1])
                errors[ti,j,:,2]+=m[:,2]*len(q)/len(ids)
    allowed=(errors[...,0]<=np.asarray(read(OLD/"space.json")["tolerance"])[...,None])&(errors[...,1]>=-1e-7)
    if not np.isfinite(errors).all(): raise ValueError("Non-finite attention calibration")
    codes=space.constant("s_relu",PAIR[-2],"g_secant")
    hard=forward_model(bb,"selected",codes); mixed=forward_model(bb,"search")
    xx=noise(713,ids[:2]); tt=jnp.array([801,201]); yy=jnp.asarray(labels[ids[:2]],jnp.int32)
    gates=tuple(jnp.eye(len(o))[c] for o,c in zip(CHOICES,codes))
    a=jax.jit(hard)(w,xx,tt,yy); b=jax.jit(mixed)(w,xx,tt,yy,gates)
    difference=float(jnp.max(jnp.abs(a-b)))
    if not np.isfinite(difference) or difference>1e-3: raise ValueError(("Soft/hard mismatch",difference))
    save(OUT/"route-check.json",dict(allowed=allowed.tolist(),metrics=errors.tolist(),
         metric_order=["mean_row_sum_error","min_probability","mean_squared_weight_error"],
         images=len(ids),hard_mixed_max_error=difference,checkpoint=ref["checkpoint_sha256"],
         teacher_cache=teacher["file_sha256"],split=ref["split_sha256"]))
    print("Calibration complete",allowed.sum(axis=(0,1)),difference,flush=True)


if __name__=="__main__": main()
