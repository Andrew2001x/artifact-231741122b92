"""Paired noise-prediction MSE on fixed training-set partitions."""
import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from .all_approx import cfg_data, checkpoint
from .fair_ddpm_routes import predictor
from .io import mnist, sha
from .model import Backbone, noise


def fixed_denoising_mse(weight,role,codes,split,time_seed,noise_seed):
    if split not in ("calibration","validation"):
        raise ValueError("A held-out training partition is required")
    partitions="results/split_indices.npz"
    with np.load(partitions) as parts:
        ids=parts[split]
        if (len(ids)!={"calibration":512,"validation":2000}[split] or len(np.unique(ids))!=len(ids)
                or any(np.intersect1d(ids,parts[k]).size for k in parts.files if k!=split)):
            raise ValueError(("Invalid noise evaluation partition",split))
    cfg=cfg_data(); bb=Backbone(cfg); w=checkpoint(weight)
    images,labels=mnist(cfg["asset_dir"])
    times=np.random.default_rng(time_seed).integers(0,len(bb.alpha),size=len(ids),dtype=np.int32)
    predict=jax.jit(predictor(bb,role,codes)); alpha=jnp.asarray(bb.alpha)
    total=0.
    for offset in range(0,len(ids),32):
        ii=ids[offset:offset+32]; t=jnp.asarray(times[offset:offset+len(ii)])
        clean=jnp.asarray(images[ii,...,None],dtype=jnp.float32)/127.5-1.
        eps=noise(noise_seed,ii); a=alpha[t,None,None,None]
        pred=predict(w,jnp.sqrt(a)*clean+jnp.sqrt(1-a)*eps,t,jnp.asarray(labels[ii],jnp.int32))
        total+=float(jnp.mean(jnp.square(pred-eps)))*len(ii)
    mse=total/len(ids)
    if not np.isfinite(mse) or mse<0: raise ValueError(("Invalid denoising MSE",mse))
    return dict(mse=mse,checkpoint_sha256=sha(weight),split=split,images=len(ids),split_sha256=sha(partitions),
                timestep_seed=time_seed,noise_seed=noise_seed,ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                times_sha256=hashlib.sha256(times.tobytes()).hexdigest())
