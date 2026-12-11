"""Isolated steady-state timing; does not save or change the S0 training state."""
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import jax
import jax.numpy as jnp
import numpy as np
from secure_diff_nas.cli import config
from secure_diff_nas.io import save
from secure_diff_nas.model import Backbone,noise
from secure_diff_nas.datasets import load_dataset
from secure_diff_nas.joint_fss_train import prepare_stage


def main():
    root=Path('results/cifar10_joint_fss_v1')
    cfg=config(root/'student-runtime-32768.yaml');bb=Backbone(cfg)
    with np.load(root/'teacher50-states-4096.npz') as pack:states,labels=pack['states'],pack['labels']
    real,y=load_dataset(cfg,'train')
    with np.load(cfg['split_indices']) as pack:ids=pack['classifier_train']
    times=np.asarray(cfg['student_timesteps']);previous=np.r_[times[1:],0]
    def batch(index):
        rng=np.random.default_rng(np.random.SeedSequence([3341,index]));slot=int(rng.integers(5))
        t=times[slot];a=bb.alpha[t];ap=bb.alpha[previous[slot]]
        selected=rng.integers(len(states),size=24);ii=rng.choice(ids,8,replace=False)
        eps=noise(3341*100000+index,ii,bb.image_shape)
        x=jnp.sqrt(a)*(jnp.asarray(real[ii],jnp.float32)/127.5-1)+jnp.sqrt(1-a)*eps
        return (jnp.concatenate([states[selected,slot],x]),jnp.full(32,t,jnp.int32),
                np.r_[labels[selected],y[ii]].astype(np.int32),states[selected,slot+1],eps,a,ap)
    predict=lambda w,x,t,y:bb.teacher.apply({'params':w},x,t,y)
    state,update=prepare_stage('transition',predict,bb,bb.weights,3341)
    started=time.monotonic();state,loss=update(state,*batch(0));jax.block_until_ready(state)
    compile_and_first=time.monotonic()-started;durations=[]
    for index in range(1,41):
        started=time.monotonic();state,loss=update(state,*batch(index));jax.block_until_ready(state)
        if not np.isfinite(np.asarray(loss)).all():raise ValueError('nonfinite isolated timing loss')
        durations.append(time.monotonic()-started)
    value=dict(kind='isolated runtime estimation on real 4096-case cache; not S0 training or a quality result',
         logical_batch=32,micro_batch=4,measured_updates=40,compile_and_first_update_s=compile_and_first,
         mean_s_per_update=float(np.mean(durations[5:])),median_s_per_update=float(np.median(durations[5:])),
         p90_s_per_update=float(np.quantile(durations[5:],.9)),
         projected_50000_update_h=float(np.mean(durations[5:])*50000/3600),checkpoint_writes_included=False,
         devices=[str(device) for device in jax.devices()])
    save(root/'pipeline/distillation-timing.json',value);print(value,flush=True)


if __name__=='__main__':main()
