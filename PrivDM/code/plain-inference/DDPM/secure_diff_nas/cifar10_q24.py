"""Independent, resumable integer diffusion simulation for each frozen formal weight."""
import argparse
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np

from .cli import config
from .io import read,save,sha

_NET=None


def initialize(work):
    global _NET,_SAMPLER,_POLICIES,_NOISE,_LABELS
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/cipher'))
    from matched_reference import ReferenceNet
    work=Path(work)
    _NET=ReferenceNet(work/'fixture/weights',groups=16,epsilon=1e-5,modern=True)
    _SAMPLER=np.load(work/'fixture/sampler.npz')
    _POLICIES=[]
    lines=iter((work/'fixture/site-policy-steps.txt').read_text().splitlines());next(lines)
    for _ in range(5):
        _,count=map(int,next(lines).split());local={}
        for _ in range(count):
            site,*choices=next(lines).split();local[site]=dict(zip(('silu','exp','recip','norm'),choices))
        _POLICIES.append(local)
    _NOISE=np.load(work/'noise.npy',mmap_mode='r');_LABELS=np.load(work/'labels.npy',mmap_mode='r')


def simulate(task):
    start,end,destination=task
    from fixed import scale,Q
    policy=dict(silu='native',exp='native',recip='native',norm='native');result=[]
    for index in range(start,end):
        x=np.array(_NOISE[index],copy=True)
        for row,pos,local in zip(_SAMPLER['transitions'],_SAMPLER['position'],_POLICIES):
            _NET.sites=local
            pred=_NET.predict(x,pos,int(_LABELS[index]),[policy]*4)
            clean=np.clip(scale(x-scale(pred,row[2]),row[3]),-Q,Q)
            x=scale(clean,row[4])+scale(pred,row[5])
        result.append(x)
    path=Path(destination);tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,np.asarray(result,np.int64));os.replace(tmp,path)
    return end-start


def generate(cfg,key):
    from .cifar10_frozen import validate_manifest
    root=Path(cfg['run_dir']);gate=validate_manifest(root/'test-ready.json')
    if key not in gate['checkpoints']:raise ValueError('Q24 requires a frozen formal weight')
    meta=read(root/key/'complete.json');weight=Path(meta['checkpoint'])
    if sha(weight)!=gate['checkpoints'][key]:raise ValueError('frozen weight changed')
    source=root/'evaluation/test'/key/'seed-8341.npz';pack=np.load(source)
    if str(pack['checkpoint_sha256'])!=sha(weight):raise ValueError('float reference weight mismatch')
    work=root/'evaluation/q24'/key;work.mkdir(parents=True,exist_ok=True)
    signature=dict(checkpoint_sha256=sha(weight),float_archive_sha256=sha(source),
                   count=10000,seed=8341,codes=meta['codes'],profile_sha256=sha(cfg['profile_manifest']))
    spec=work/'config.json'
    if spec.exists() and read(spec)!=signature:raise ValueError('Q24 simulation specification changed')
    save(spec,signature)
    if (work/'generated.json').exists():
        done=read(work/'generated.json')
        if done['archive_sha256']!=sha(work/'images.npz'):raise ValueError('Q24 archive changed')
        return
    # Export the same checkpoint, schedule, and public site policies as real requests.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/cipher'))
    from cifar10_capacity import prepare
    from .joint_fss_space import Space
    policies=None if meta['codes'] is None else Space().policies(meta['codes'])
    fixture=work/'fixture';fixture.mkdir(exist_ok=True)
    if not (fixture/'fixture.json').exists():prepare(dict(cfg,_request_checkpoint=str(weight),_request_policy=policies),fixture,5)
    ids=pack['generation_ids'][:10000];labels=pack['labels'][:10000]
    if not (work/'noise.npy').exists():
        from .model import noise
        from fixed import enc
        np.save(work/'noise.npy',enc(np.asarray(noise(8341,ids,(32,32,3)))))
    np.save(work/'labels.npy',labels)
    chunks=work/'chunks';chunks.mkdir(exist_ok=True)
    tasks=[]
    for start in range(0,10000,16):
        end=min(start+16,10000);dest=chunks/f'{start:05d}.npy'
        if dest.exists():
            if np.load(dest,mmap_mode='r').shape!=(end-start,32,32,3):raise ValueError('incomplete Q24 chunk')
        else:tasks.append((start,end,str(dest.resolve())))
    workers=int(os.environ.get('FDM_Q24_WORKERS','16'))
    with mp.get_context('spawn').Pool(workers,initialize,(str(work.resolve()),)) as pool:
        remaining=sum(task[1]-task[0] for task in tasks)
        for count in pool.imap_unordered(simulate,tasks,chunksize=1):
            remaining-=count;save(work/'status.json',dict(completed=10000-remaining,target=10000,workers=workers))
    integer=np.concatenate([np.load(chunks/f'{start:05d}.npy') for start in range(0,10000,16)])
    images=np.clip((integer.astype(np.float64)/(1<<24)+1)*.5,0,1).astype(np.float32)
    float_images=pack['images'][:10000];difference=np.abs(images-float_images)
    from .all_approx import write_npz
    for name,value in [('images',images),('float-images',float_images)]:
        write_npz(work/(name+'.npz'),images=value,labels=labels,generation_ids=ids,seed=8341,
                  checkpoint_sha256=sha(weight),reference_indices=pack['reference_indices'])
    save(work/'generated.json',dict(**signature,archive_sha256=sha(work/'images.npz'),
         pixel_mean_abs=float(difference.mean()),pixel_max_abs=float(difference.max()),
         pixel_rmse=float(np.sqrt(np.mean(np.square(difference,dtype=np.float64)))),
         comparison='Q24 integer reference versus float using identical checkpoint, label, seed, sample IDs and DDIM schedule'))


def score(cfg,key):
    from .cifar10_metrics import score_archive
    root=Path(cfg['run_dir']);work=root/'evaluation/q24'/key
    # The existing frozen-manifest access marker is installed by final float scoring.
    adjusted=dict(cfg,run_dir=str(root/'metric-inputs'),final_n=10000)
    q24=score_archive(adjusted,work/'images.npz','test')
    floating=score_archive(adjusted,work/'float-images.npz','test')
    result=dict(numerical=read(work/'generated.json'),q24=q24,floating=floating,
         fid_delta=q24['fid_std']-floating['fid_std'],class_acc_delta=q24['class_acc']-floating['class_acc'],
         kid_delta=q24['kid']-floating['kid'],authenticated_equality_scope='3 full requests per arm, separate receipts')
    save(work/'quality.json',result)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','score']);p.add_argument('--key',required=True)
    p.add_argument('--config',type=Path,default=Path(os.environ.get('FDM_CONFIG','secure_diff_nas/configs/cifar10_search.yaml')))
    a=p.parse_args();(generate if a.action=='generate' else score)(config(a.config),a.key)


if __name__=='__main__':main()
