"""Fine-tune through the five DDIM updates with a training-only conditional critic."""
import argparse
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn, serialization

from .all_approx import (GRID, OLD, PREV, TRAIN_STATES, cfg_data, checkpoint, generate,
                         SPLIT_INDICES, group_path, model_spec, network, save_checkpoint, trajectory)
from .datasets import generation_plan, load_dataset
from .io import save, sha, table
from .model import Backbone


class ConditionalCritic(nn.Module):
    num_classes: int = 10

    @nn.compact
    def __call__(self, x, labels):
        for width in (32,64,96):
            x=nn.leaky_relu(nn.Conv(width,(3,3),strides=(2,2),padding="SAME")(x),negative_slope=.2)
        h=nn.leaky_relu(nn.Dense(128)(x.reshape((len(x),-1))),negative_slope=.2)
        projection=(nn.Embed(self.num_classes,128)(labels)*h).sum(axis=-1)/np.sqrt(128.)
        return nn.Dense(1)(h)[:,0]+projection, nn.Dense(self.num_classes)(h), h


# Compatibility alias for the existing MNIST reproduction entry points.
DigitCritic = ConditionalCritic


def main(name,seed,warm,stops):
    cfg=cfg_data(); bb=Backbone(cfg); net=network(bb,name)
    root=group_path(name,seed)
    warm_path=root/f"u{warm}"/"checkpoint.npz"
    w=checkpoint(warm_path);ema=w
    run=trajectory(net,bb.alpha,GRID,PREV)
    critic=ConditionalCritic(bb.spec.num_classes)
    v=critic.init(jax.random.PRNGKey(seed),jnp.zeros((1,*bb.image_shape)),jnp.zeros(1,jnp.int32))["params"]
    gen_opt=optax.chain(optax.clip_by_global_norm(2.),optax.adamw(4e-5,b1=.5,b2=.99,weight_decay=1e-5))
    dis_opt=optax.chain(optax.clip_by_global_norm(4.),optax.adamw(1e-4,b1=.5,b2=.99,weight_decay=1e-5))
    gs,ds=gen_opt.init(w),dis_opt.init(v)
    @jax.jit
    def update(params,avg,disc,st,dt,z,y,teacher_image,real):
        fake,back=jax.vjp(lambda p:jnp.clip(run(p,z,y)[0],-1.,1.),params)
        ce=lambda logits:optax.softmax_cross_entropy_with_integer_labels(logits,y).mean()
        def dis_loss(q):
            r,cls,_=critic.apply({"params":q},real,y)
            f,_,_=critic.apply({"params":q},jax.lax.stop_gradient(fake),y)
            return jax.nn.softplus(-r).mean()+jax.nn.softplus(f).mean()+ce(cls)
        dl,dv=jax.value_and_grad(dis_loss)(disc)
        delta,dt=dis_opt.update(dv,dt,disc);disc=optax.apply_updates(disc,delta)
        real_features=critic.apply({"params":disc},real,y)[2].mean(0)
        def gen_loss(x):
            score,cls,features=critic.apply({"params":disc},x,y)
            return (jax.nn.softplus(-score).mean()+.8*ce(cls)+4*jnp.abs(x-teacher_image).mean()
                    +.3*jnp.abs(features.mean(0)-real_features).mean())
        gl,gx=jax.value_and_grad(gen_loss)(fake)
        dw,=back(gx)
        delta,st=gen_opt.update(dw,st,params);params=optax.apply_updates(params,delta)
        avg=jax.tree_util.tree_map(lambda a,b:a+.01*(b-a),avg,params)
        return params,avg,disc,st,dt,gl,dl
    with np.load(TRAIN_STATES) as training:
        states=training["states"]; starts=states[:,0].copy(); ends=np.clip(states[:,-1],-1.,1.)
        yy=training["labels"];del states
    real,labels=load_dataset(cfg,"train")
    with np.load(SPLIT_INDICES) as spl:
        ids=spl["classifier_train"];pilot=spl["pilot"];valid=spl["validation"]
    classes=[ids[labels[ids]==c] for c in range(10)]
    statefile=root/f"image-fit-from-{warm}.msgpack"
    start=0
    if statefile.exists():
        loaded=serialization.from_bytes((w,ema,v,gs,ds,0),statefile.read_bytes())
        w,ema,v,gs,ds,start=loaded
    records=[];begin=time.monotonic()
    def publish(i):
        target=root/f"image{warm}-{i}";target.mkdir(exist_ok=True)
        path=target/"checkpoint.npz"
        if not path.exists():save_checkpoint(path,ema)
        save(target/"configuration.json",dict(**model_spec(name),seed=seed,updates=warm+i,warm_updates=warm,
             image_updates=i,checkpoint=str(path),checkpoint_sha256=sha(path),teacher_sha256=cfg["release_sha256"],
             student_times=GRID.tolist(),previous=PREV.tolist(),teacher_steps=50,
             supervision="five-step hinge-free logistic adversarial / conditional class / paired teacher L1 / feature matching",
             critic_training_indices="classifier_train",weights="EMA 0.99"))
        for split,ii in (("pilot",pilot),("validation",valid)):
            f=target/f"{split}.npz"
            if not f.exists():
                if bb.spec.name=="cifar10":
                    plan=generation_plan(cfg,split,ii)
                    generate(net,ema,bb.alpha,plan["generation_ids"],plan["labels"],343,f,
                             image_shape=bb.image_shape,reference_indices=plan["reference_indices"])
                else:
                    generate(net,ema,bb.alpha,ii,labels[ii],343,f,image_shape=bb.image_shape)
    if start in stops:publish(start)
    for i in range(start,max(stops)):
        rng=np.random.default_rng(np.random.SeedSequence([1559,seed,i]))
        selected=rng.integers(len(starts),size=32)
        y=yy[selected].astype(np.int32)
        ri=np.array([rng.choice(classes[c]) for c in y])
        ref=real[ri].astype(np.float32)/127.5-1
        w,ema,v,gs,ds,gl,dl=update(w,ema,v,gs,ds,starts[selected],y,ends[selected],ref)
        gv,dv=float(gl),float(dl)
        if not np.isfinite([gv,dv]).all():raise FloatingPointError(f"nonfinite at {i}")
        if (i+1)%100==0:
            print(name,seed,i+1,round(gv,4),round(dv,4),flush=True)
            records.append(dict(step=i+1,generator=gv,critic=dv,elapsed_s=time.monotonic()-begin))
        if i+1 in stops:
            tmp=statefile.with_suffix(".tmp");tmp.write_bytes(serialization.to_bytes((w,ema,v,gs,ds,i+1)));tmp.replace(statefile)
            publish(i+1)
    if records:table(root/f"image-training-{warm}-{start}-{max(stops)}.csv",records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name");p.add_argument("--seed",type=int,default=2342);p.add_argument("--warm",type=int,default=3000)
    p.add_argument("--stops",type=int,nargs="+",default=[500,1500,3500])
    a=p.parse_args();main(a.name,a.seed,a.warm,sorted(set(a.stops)))
