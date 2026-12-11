"""Training-kernel smoke on real CIFAR geometry; isolated from experiment results."""
import argparse
from pathlib import Path
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from .cli import config
from .io import save
from .model import Backbone
from .joint_fss_train import prepare_stage


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('secure_diff_nas/configs/cifar10_search.yaml'))
    a=p.parse_args();cfg=config(a.config);bb=Backbone(cfg,require_checkpoint=False)
    weights=bb.teacher.init(jax.random.PRNGKey(991),jnp.zeros((1,*bb.image_shape)),jnp.array([801]),jnp.array([0]))['params']
    predict=lambda w,x,t,y:bb.teacher.apply({'params':w},x,t,y)
    x=jax.random.normal(jax.random.PRNGKey(1991),(32,*bb.image_shape))*.1
    labels=jnp.arange(32,dtype=jnp.int32)%10;t=jnp.full((32,),601,jnp.int32)
    states=jnp.repeat(x[:8,None],6,axis=1)
    batches=dict(transition=(x,t,labels,x[:24],x[24:],bb.alpha[601],bb.alpha[401]),
                 terminal=(states,labels[:8]),image=(x,labels,x,x))
    result={}
    for phase,batch in batches.items():
        begin=time.monotonic();state,update=prepare_stage(phase,predict,bb,weights,3342)
        state,loss=update(state,*batch);values=np.asarray(loss)
        if not np.isfinite(values).all():raise FloatingPointError((phase,values))
        result[phase]=dict(loss=values.tolist(),compile_and_update_s=time.monotonic()-begin)
        print(phase,result[phase],flush=True)
        del state,update;jax.clear_caches()
    save(a.output,dict(status='pass',kind='random initialized formal shape kernel smoke, not experimental evidence',
                     stages=result))


if __name__=='__main__':main()
