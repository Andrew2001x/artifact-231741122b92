"""Fixed development-only learning curves; never used for final test selection."""
import argparse
import os
from pathlib import Path

import numpy as np

from .cli import config
from .io import read,save,sha


def denoising_mse(cfg,bb,weights):
    import jax
    import jax.numpy as jnp
    from .model import noise
    from .datasets import load_dataset
    real,labels=load_dataset(cfg,'train')
    with np.load(cfg['split_indices']) as splits:ids=splits['pilot']
    times=np.asarray(cfg['student_timesteps'],np.int32)
    evaluate=jax.jit(lambda w,x,t,y:bb.teacher.apply({'params':w},x,t,y))
    total=0.;elements=0
    for off in range(0,len(ids),8):
        ix=ids[off:off+8];t=times[np.arange(off,off+len(ix))%5]
        eps=noise(51934,ix,bb.image_shape);a=jnp.asarray(bb.alpha)[t,None,None,None]
        x=jnp.sqrt(a)*(real[ix].astype(np.float32)/127.5-1)+jnp.sqrt(1-a)*eps
        error=np.asarray(evaluate(weights,x,jnp.asarray(t),jnp.asarray(labels[ix],jnp.int32))-eps)
        total+=float(np.square(error,dtype=np.float64).sum());elements+=error.size
    return dict(mse=total/elements,n=len(ids),split='pilot',noise_seed=51934,official_test_used=False)


def images(cfg,key):
    import jax
    import jax.numpy as jnp
    from .model import Backbone,noise
    from .all_approx import checkpoint,write_npz
    from .joint_fss_routes import forward_model
    from .joint_fss_train import trajectory
    root=Path(cfg['run_dir']);meta=read(root/key/'complete.json');bb=Backbone(cfg)
    predict=forward_model(bb,'official' if meta['role']=='official' else 'selected',meta['codes'])
    run=jax.jit(lambda w,z,y:trajectory(predict,bb)(w,z,y)[:,-1])
    # Pilot IDs are disjoint from teacher gates, selection, and final generation.
    ids=np.arange(500,dtype=np.uint32)+200_000_000;labels=np.arange(500,dtype=np.int32)%10
    for step in (1000,3000,7100,15000):
        weight=root/key/f'pilot-{step}.npz';folder=root/'evaluation/pilot'/key/str(step)
        folder.mkdir(parents=True,exist_ok=True);destination=folder/'images.npz'
        if destination.exists():continue
        values=[];weights=checkpoint(weight)
        for off in range(0,500,8):
            y=labels[off:off+8]
            value=np.asarray(run(weights,noise(7341,ids[off:off+8],bb.image_shape),jnp.asarray(y)))
            if not np.isfinite(value).all():raise FloatingPointError('pilot generation')
            values.append(np.clip((value+1)*.5,0,1))
        write_npz(destination,images=np.concatenate(values),labels=labels,generation_ids=ids,seed=7341,
                  checkpoint_sha256=sha(weight),reference_indices=np.empty(0,np.int32))


def score(cfg,key):
    from .cifar10_metrics import score_archive
    root=Path(cfg['run_dir']);records=[]
    for step in (1000,3000,7100,15000):
        source=root/'evaluation/pilot'/key/str(step)/'images.npz'
        path=source.with_suffix('.metrics.json')
        value=read(path) if path.exists() else score_archive(dict(cfg,selection_holdout=500),source,'pilot')
        records.append(dict(step=step,metrics=value))
    save(root/'evaluation/pilot'/key/'curve.json',dict(records=records,official_test_used=False,
         purpose='development learning curve only; FID-500 is not final FID-50000'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['images','score']);p.add_argument('--key',required=True)
    a=p.parse_args();cfg=config(Path(os.environ['FDM_CONFIG']));(images if a.action=='images' else score)(cfg,a.key)
