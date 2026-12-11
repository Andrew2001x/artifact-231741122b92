"""Original-function five-step student, sharing the registered transition objective."""
import argparse
import os
from pathlib import Path
import time

from .cli import config
from .io import read,save,sha


def deployment(cfg,path):
    import yaml
    cfg=dict(cfg)
    cfg['distillation_teacher_checkpoint']=cfg['teacher_checkpoint']
    cfg['distillation_teacher_sha256']=cfg['release_sha256']
    cfg['teacher_checkpoint']=str(path);cfg['release_sha256']=sha(path)
    cfg['teacher_step']=read(path.parent/'complete.json')['updates']
    cfg['common_start_checkpoint']=str(path)
    target=Path(cfg['run_dir'])/'deployment-runtime.yaml'
    tmp=target.with_suffix('.partial');tmp.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    tmp.replace(target)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['configure','cache','distill'])
    p.add_argument('--config',type=Path,default=Path('secure_diff_nas/configs/cifar10_search.yaml'))
    p.add_argument('--count',type=int,default=32768)
    p.add_argument('--updates',type=int,default=50000)
    a=p.parse_args();cfg=config(a.config);root=Path(cfg['run_dir'])
    if a.action=='configure':
        import yaml
        teacher=read(root/'teacher/teacher_t0.json')
        cfg.update(teacher_checkpoint=teacher['checkpoint'],release_sha256=teacher['checkpoint_sha256'],
                   teacher_step=teacher['updates'],teacher_cache=a.count,
                   teacher_cache_path=str(root/f'teacher50-states-{a.count}.npz'))
        target=root/f'student-runtime-{a.count}.yaml'
        target.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        print(target);return
    os.environ['FDM_CONFIG']=str(a.config.resolve())
    from .all_approx import checkpoint,save_checkpoint,teacher_cache
    if a.action=='cache': teacher_cache();return
    import jax
    import numpy as np
    from flax import serialization
    from .model import Backbone
    from .joint_fss_train import Batches,prepare_stage
    from .fair_ddpm_train import atomic_state,write_status
    bb=Backbone(cfg)
    folder=root/'student-s0';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        meta=read(folder/'complete.json')
        if meta['updates']!=a.updates or meta['checkpoint_sha256']!=sha(folder/'weights.npz'):
            raise ValueError('student completion differs from requested run')
        deployment(cfg,folder/'weights.npz');return
    predict=lambda w,x,t,y:bb.teacher.apply({'params':w},x,t,y)
    state,update=prepare_stage('transition',predict,bb,bb.weights,3341)
    data=Batches(cfg,bb,3341)
    start=0;resume=folder/'resume.msgpack'
    if resume.exists():state,start=serialization.from_bytes((state,0),resume.read_bytes())
    started=time.monotonic()
    for i in range(int(start),a.updates):
        state,loss=update(state,*data.batch('transition',i))
        value=float(np.asarray(loss)[0])
        if not np.isfinite(value):raise FloatingPointError(value)
        if i==0 or (i+1)%100==0:
            print('student-s0',i+1,value,flush=True)
            write_status(folder,i+1,a.updates,time.monotonic()-started,loss=value)
        if (i+1)%500==0 or i+1==a.updates:atomic_state(resume,(state,i+1))
    path=folder/'weights.npz';save_checkpoint(path,state[0])
    save(folder/'complete.json',dict(updates=a.updates,teacher_sha256=cfg['release_sha256'],
         checkpoint=str(path),checkpoint_sha256=sha(path),function_policy='original_functions'))
    deployment(cfg,path)


if __name__=='__main__':main()
