"""Paired full-network DDPM training on the training partition of MNIST."""
import argparse
import hashlib
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.traverse_util import flatten_dict

from .all_approx import cfg_data, checkpoint, save_checkpoint
from .datasets import load_dataset
from .io import read, save, sha
from .model import Backbone


OUT = Path("results/fair_ddpm_v1")
TRAIN_STEPS = 40000
BATCH = 128
EMA = 0.999
LEARNING_RATE = 1e-4
GEN_SEEDS = (8341, 8342, 8343)
FORMAL_SEEDS = (3342, 3343, 3344)
SEARCH_SEEDS = (52901, 52902, 52903, 52904)


class TrainingData:
    def __init__(self, cfg, seed):
        self.seed = seed
        self.cifar = cfg.get('dataset') == 'cifar10'
        self.images, self.labels = load_dataset(cfg, "train")
        self.split_path = Path(cfg.get('split_indices',Path(cfg["run_dir"])/"split_indices.npz"))
        with np.load(self.split_path) as split:
            self.ids = split["classifier_train"]
            reserved=[key for key in ("calibration","pilot","architecture_fit","selection_holdout","validation")
                      if key in split.files]
            assert all(not np.intersect1d(self.ids, split[key]).size for key in reserved)
        self.epoch = -1
        self.steps = len(self.ids) // BATCH

    def batch(self, step):
        epoch, offset = divmod(step, self.steps)
        if epoch != self.epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, 3817]))
            self.order = rng.permutation(self.ids)
            self.epoch = epoch
        ids = self.order[offset*BATCH:(offset+1)*BATCH]
        images=self.images[ids].copy()
        if self.cifar:
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,step,93817]))
            flip=rng.random(len(ids))<.5
            images[flip]=images[flip,:,::-1,:]
        return images, self.labels[ids].astype(np.int32)


def atomic_state(path, state):
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(serialization.to_bytes(state))
    tmp.replace(path)


def native_init(bb, seed):
    return bb.teacher.init(jax.random.PRNGKey(seed), jnp.zeros((1,*bb.image_shape)),
                           jnp.ones(1,jnp.int32), jnp.zeros(1,jnp.int32))["params"]


def training_step(predict, alpha, micro, optimizer, ema_decay=EMA, dropout=False):
    if BATCH % micro:
        raise ValueError("Microbatch must divide the shared logical batch")
    pieces = BATCH // micro
    def objective(w, x, t, y, eps, key):
        prediction=predict(w,x,t,y,key) if dropout else predict(w,x,t,y)
        return jnp.mean(jnp.square(prediction - eps))
    value_grad = jax.value_and_grad(objective)
    @jax.jit
    def train(w, state, ema, images, labels, key):
        tkey, nkey = jax.random.split(key)
        x = images.astype(jnp.float32) / 127.5 - 1
        # A one-based schedule includes alpha_bar[0]=1 and trains on t=1..T.
        lower = 1 if len(alpha) == 1001 else 0
        t = jax.random.randint(tkey, (BATCH,), lower, len(alpha))
        eps = jax.random.normal(nkey, x.shape)
        a = alpha[t, None, None, None]
        x = jnp.sqrt(a)*x + jnp.sqrt(1-a)*eps
        def accumulate(grads, batch):
            loss, grad = value_grad(w, *batch)
            return jax.tree_util.tree_map(jnp.add, grads, grad), loss
        batches = tuple(z.reshape((pieces, micro) + z.shape[1:]) for z in (x,t,labels,eps))
        batches=(*batches,jax.random.split(jax.random.fold_in(key,93817),pieces))
        grads, losses = jax.lax.scan(accumulate, jax.tree_util.tree_map(jnp.zeros_like, w), batches)
        grads = jax.tree_util.tree_map(lambda v: v/pieces, grads)
        delta, state = optimizer.update(grads, state, w)
        w = optax.apply_updates(w, delta)
        ema = jax.tree_util.tree_map(lambda e, v: ema_decay*e+(1-ema_decay)*v, ema, w)
        return w, state, ema, losses.mean()
    return train


def write_status(folder, step, target, spent, **extra):
    save(folder/"status.json", dict(step=step, target=target, active_seconds=spent,
                                   updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra))


def train_model(role, seed, folder, steps=TRAIN_STEPS, micro=32, source=None, budget=None, lr=LEARNING_RATE):
    if (folder/"done.json").is_file() and read(folder/"done.json")["updates"]>=steps:
        return
    folder.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    cfg = cfg_data()
    bb = Backbone(cfg,require_checkpoint=not (role == "native" and source is None))
    if role == "native":
        if bb.spec.name=='cifar10':
            predict=lambda w,x,t,y,key:bb.teacher.apply({'params':w},x,t,y,deterministic=False,rngs={'dropout':key})
        else:
            predict = lambda w,x,t,y: bb.teacher.apply({"params":w},x,t,y)
    else:
        from .fair_ddpm_routes import predictor
        predict = predictor(bb, role)
    weights = checkpoint(source) if source else native_init(bb,seed)
    optimizer = optax.chain(optax.clip_by_global_norm(1.),
        optax.adam(lr) if bb.spec.name=='cifar10' else optax.adamw(lr,weight_decay=1e-4))
    state, ema = optimizer.init(weights), weights
    batcher = TrainingData(cfg, seed)
    initial_hash=hashlib.sha256()
    for key,value in sorted(flatten_dict(weights).items()):
        arr=np.asarray(value)
        initial_hash.update(("/".join(key)+str(arr.dtype)+str(arr.shape)).encode())
        initial_hash.update(arr.tobytes())
    first=batcher.batch(0)
    save(folder/"origin.json",dict(parameters=initial_hash.hexdigest(),
         first_batch=hashlib.sha256(first[0].tobytes()+first[1].tobytes()).hexdigest(),
         data_seed=seed,noise_seed=seed+735193,from_development_checkpoint=source is not None))
    ema_decay=float(cfg.get("teacher_ema",0.9999 if bb.spec.name=="cifar10" else EMA))
    update = training_step(predict, jnp.asarray(bb.alpha), micro, optimizer, ema_decay,
                           dropout=bb.spec.name=='cifar10' and role=='native')
    ck = folder/"resume.msgpack"
    config = dict(role=role, seed=seed, batch=BATCH, micro=micro, steps=steps, lr=lr,
                  ema=ema_decay, budget_seconds=budget, source_sha256=sha(source) if source else None,
                  train_ids=len(batcher.ids), split_sha256=sha(batcher.split_path),
                  dataset=bb.spec.name,image_shape=list(bb.image_shape))
    if (folder/"config.json").exists():
        old=read(folder/'config.json')
        if {k:v for k,v in old.items() if k!='steps'}!={k:v for k,v in config.items() if k!='steps'} or old['steps']>steps:
            raise ValueError(f"Configuration changed in {folder}")
    save(folder/"config.json",config)
    step, past = 0, 0.
    reserved_at=os.environ.get("FDM_FAIR_RESERVED_AT")
    startup=(time.time()-float(reserved_at))-(time.monotonic()-begin) if reserved_at else 0.
    value=None
    if ck.exists():
        weights, state, ema, step, past = serialization.from_bytes((weights,state,ema,0,0.),ck.read_bytes())
        prior=folder/"status.json"
        if prior.exists(): value=read(prior).get("loss")
    last = time.monotonic()
    last_step = step
    write_status(folder,step,steps,past,phase="compile/resume",seed=seed,role=role)
    rng = jax.random.PRNGKey(seed+735193)
    rate = None
    while step < steps:
        images, labels = batcher.batch(step)
        weights, state, ema, loss = update(weights,state,ema,images,labels,jax.random.fold_in(rng,step))
        value = float(loss)
        if not np.isfinite(value):
            raise FloatingPointError((role,seed,step,value))
        step += 1
        spent = past + max(0.,startup) + time.monotonic()-begin
        if step in (1,8,32) or step%100==0 or step==steps:
            now=time.monotonic()
            rate=(now-last)/max(1,step-last_step)
            write_status(folder,step,steps,spent,phase="training",seed=seed,role=role,
                         seconds_per_update=rate,loss=value)
            print(role,seed,step,"loss",round(value,6),"s/update",round(rate,4),flush=True)
            last,last_step=now,step
        if step%500==0 or step==steps:
            atomic_state(ck,(weights,state,ema,step,spent))
        if bb.spec.name=='cifar10' and step%10000==0:
            snapshot=folder/f'ema-{step}.npz'
            save_checkpoint(snapshot,ema)
            save(snapshot.with_suffix('.json'),dict(updates=step,checkpoint_sha256=sha(snapshot)))
            from .cifar10_pilot import denoising_mse
            save(folder/f'pilot-{step}.json',denoising_mse(cfg,bb,ema))
        if budget is not None and spent+3.+(rate if step>=8 and rate else 0.)>=budget:
            break
    save_checkpoint(folder/"weights.npz", ema)
    active = past+max(0.,startup)+time.monotonic()-begin
    save(folder/"done.json",dict(**config,updates=step,active_seconds=active,loss=value,
                                 checkpoint_sha256=sha(folder/"weights.npz")))
    write_status(folder,step,steps,active,phase="complete",loss=value,seed=seed,role=role)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("role"); p.add_argument("seed",type=int); p.add_argument("folder",type=Path)
    p.add_argument("--steps",type=int,default=TRAIN_STEPS)
    p.add_argument("--micro",type=int,default=32); p.add_argument("--source",type=Path)
    p.add_argument("--budget",type=float); p.add_argument("--lr",type=float,default=LEARNING_RATE)
    a=p.parse_args()
    train_model(a.role,a.seed,a.folder,a.steps,a.micro,a.source,a.budget,a.lr)
