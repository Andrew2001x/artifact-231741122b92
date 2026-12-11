"""Isolated train -> floating quality -> authenticated five-step FSSDM runs."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'implement-stage/fssdm_aligned'
BASE=ROOT/'results/fssdm_aligned_v1'
METRICS='python'
SEED=9341
KEY='official-3342'


def now():return datetime.datetime.now().astimezone().isoformat()


def setup(dataset):
    os.chdir(ROOT);sys.path[:0]=[str(ROOT),str(SOURCE)]
    os.environ['FDM_CONFIG']=str(BASE/dataset/'config.yaml')
    import secure_diff_nas
    secure_diff_nas.__path__.insert(0,str(SOURCE/'overlay/secure_diff_nas'))
    from secure_diff_nas.cli import config
    return config(BASE/dataset/'config.yaml')


def validate_protocol(cfg):
    from secure_diff_nas.io import read,sha
    out=Path(cfg['run_dir']);protocol=read(out/'protocol.json')
    for name,digest in protocol['source_and_inputs'].items():
        if sha(name)!=digest:raise ValueError('aligned run input changed: '+name)
    return protocol


def train(cfg):
    validate_protocol(cfg)
    from secure_diff_nas.joint_fss_train import fit
    fit('official','3342')


def freeze(cfg):
    from secure_diff_nas.io import read,sha,save
    out=Path(cfg['run_dir']);protocol=validate_protocol(cfg);meta=read(out/KEY/'complete.json')
    if meta['updates']!=cfg['formal_retrain_updates'] or meta['checkpoint_sha256']!=sha(meta['checkpoint']):
        raise ValueError('incomplete aligned baseline')
    files=[out/'protocol.json',out/'classifier.pt',out/KEY/'complete.json',
           ROOT/cfg['teacher_checkpoint'],SOURCE/'secure.py']
    artifacts=dict(protocol['source_and_inputs'])
    artifacts.update({str(p.resolve()):sha(p) for p in files})
    gate=dict(checkpoints={KEY:meta['checkpoint_sha256']},artifacts=artifacts,
              n=cfg['final_n'],seeds=[SEED],training_seeds=[3342],
              scope='fixed aligned FSSDM; no architecture or checkpoint selection',
              q24_bulk_evaluation=False)
    path=out/'frozen_manifest.json'
    if path.exists() and read(path)!=gate:raise ValueError('aligned final gate changed')
    save(path,gate);save(out/'test_access.json',dict(manifest_sha256=sha(path)))
    return gate,meta


def sample(cfg):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from secure_diff_nas.all_approx import checkpoint,write_npz,GRID,PREV
    from secure_diff_nas.datasets import generation_plan,dataset_spec
    from secure_diff_nas.model import Backbone,noise
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.io import read,save,sha
    gate,meta=freeze(cfg);out=Path(cfg['run_dir']);n=int(cfg['final_n'])
    folder=out/'evaluation/test'/KEY;folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f'seed-{SEED}.npz';marker=folder/'generated.json'
    if marker.exists():
        proof=read(marker)
        if proof['images_sha256']!=sha(dest) or proof['checkpoint_sha256']!=meta['checkpoint_sha256']:
            raise ValueError('generation archive provenance changed')
        return
    plan=generation_plan(cfg,'test',np.arange(cfg['test_size'],dtype=np.int32),n)
    bb=Backbone(cfg);weights=checkpoint(meta['checkpoint'])
    generate=jax.jit(lambda w,x,y:trajectory(forward_model(bb,'official'),bb)(w,x,y)[:,-1])
    chunks=out/'pipeline/chunks';chunks.mkdir(parents=True,exist_ok=True)
    signature=dict(checkpoint_sha256=meta['checkpoint_sha256'],gate_sha256=sha(out/'frozen_manifest.json'),
                   seed=SEED,n=n,ids_sha256=hashlib.sha256(plan['generation_ids'].tobytes()).hexdigest())
    spec=chunks/'config.json'
    if spec.exists() and read(spec)!=signature:raise ValueError('sampling specification changed')
    save(spec,signature);begin=time.monotonic();shape=dataset_spec(cfg).image_shape
    for start in range(0,n,2048):
        end=min(start+2048,n);path=chunks/f'{start:05d}.npy'
        if path.exists():
            array=np.load(path,mmap_mode='r')
            if array.shape!=(end-start,*shape) or not np.isfinite(array).all():raise ValueError('invalid generation chunk')
        else:
            values=[]
            for offset in range(start,end,32):
                stop=min(offset+32,end);ids=plan['generation_ids'][offset:stop];labels=plan['labels'][offset:stop];count=len(ids)
                ids=np.pad(ids,(0,32-count),mode='edge');labels=np.pad(labels,(0,32-count),mode='edge')
                value=np.asarray(generate(weights,noise(SEED,ids,shape),jnp.asarray(labels)))[:count]
                if not np.isfinite(value).all():raise FloatingPointError('nonfinite generated images')
                values.append(np.clip((value+1)*.5,0,1))
                if offset==0:print('first generation batch finite',now(),flush=True)
            with path.with_suffix('.tmp').open('wb') as stream:np.save(stream,np.concatenate(values))
            path.with_suffix('.tmp').replace(path)
        save(out/'pipeline/generation-status.json',dict(completed=end,target=n,elapsed_seconds=time.monotonic()-begin,updated=now()))
        print('generated',cfg['dataset'],end,n,now(),flush=True)
    images=np.concatenate([np.load(chunks/f'{start:05d}.npy') for start in range(0,n,2048)])
    if cfg['dataset']=='mnist':images=images[...,0]
    freeze(cfg)
    write_npz(dest,images=images,**plan,seed=SEED,timesteps=GRID,previous_timesteps=PREV,
              checkpoint_sha256=meta['checkpoint_sha256'])
    save(marker,dict(**signature,images_sha256=sha(dest),completed=now()))


def score(cfg):
    from secure_diff_nas.io import read,save,sha
    from secure_diff_nas.cifar10_frozen import validate_manifest
    out=Path(cfg['run_dir']);validate_manifest(out/'frozen_manifest.json')
    folder=out/'evaluation/test'/KEY;path=folder/f'seed-{SEED}.npz'
    if read(folder/'generated.json')['images_sha256']!=sha(path):raise ValueError('generated images changed')
    if path.with_suffix('.metrics.json').exists():result=read(path.with_suffix('.metrics.json'))
    elif cfg['dataset']=='cifar10':
        from secure_diff_nas.cifar10_metrics import score_archive
        result=score_archive(cfg,path,'test')
    else:
        from secure_diff_nas.metrics import score_file
        result=score_file(cfg,path,'test',source=False)
    if result['n']!=cfg['final_n']:raise ValueError('incomplete quality evaluation')
    save(folder/'mean.json',dict(metrics={name:result[name] for name in ('fid_std','kid','class_acc')},
         n=result['n'],seeds=[SEED],checkpoint_sha256=read(out/KEY/'complete.json')['checkpoint_sha256'],
         images_sha256=sha(path),individual=[result],completed=now()))
    print(json.dumps(result),flush=True)


def run(cfg,gpu):
    from secure_diff_nas.io import read,save
    out=Path(cfg['run_dir']);logs=out/'pipeline';logs.mkdir(parents=True,exist_ok=True)
    from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',
             OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1',XLA_FLAGS=COMPILER_FLAGS)
    cores='40-47' if cfg['dataset']=='mnist' else '48-55'
    state=dict(dataset=cfg['dataset'],gpu=gpu,started=now(),status='running',completed=[])
    with (logs/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for action in ('train','sample','score','secure'):
                state.update(phase=action,updated=now());save(logs/'status.json',state)
                interpreter=METRICS if action=='score' else sys.executable
                command=['taskset','-c',cores,interpreter,'-u',str(Path(__file__).resolve()),action,'--dataset',cfg['dataset']]
                with (logs/(action+'.log')).open('a') as stream:
                    print(now(),shlex.join(command),file=stream,flush=True)
                    result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(action+' failed, see '+str(logs/(action+'.log')))
                state['completed'].append(action)
            state.update(status='complete',completed_at=now());save(logs/'status.json',state)
        except Exception as error:
            state.update(status='failed',error=str(error),updated=now());save(logs/'status.json',state);raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','sample','score','secure','run','launch'])
    p.add_argument('--dataset',choices=['mnist','cifar10'],required=True);p.add_argument('--gpu',type=int)
    args=p.parse_args();cfg=setup(args.dataset)
    if args.action=='launch':
        gpu=2 if args.dataset=='mnist' else 3
        memory=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(memory.strip())>=500:raise RuntimeError('assigned GPU is busy')
        out=Path(cfg['run_dir']);(out/'pipeline').mkdir(exist_ok=True)
        command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'run','--dataset',args.dataset,'--gpu',str(gpu)])
        command+=' > '+shlex.quote(str(out/'pipeline/controller.log'))+' 2>&1'
        subprocess.run([str(ROOT/'bin/tmux'),'new-window','-d','-P','-t','fdm-cifar10-v1','-n','aligned-'+args.dataset,'-c',str(ROOT),command],check=True)
    elif args.action=='secure':
        validate_protocol(cfg)
        from secure import execute
        execute(cfg)
    elif args.action=='run':run(cfg,args.gpu)
    else:globals()[args.action](cfg)


if __name__=='__main__':main()
