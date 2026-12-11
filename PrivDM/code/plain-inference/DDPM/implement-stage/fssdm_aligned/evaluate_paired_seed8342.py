"""Paired 50k evaluation of fixed aligned FSSDM against existing 20k PrivDM."""
from pathlib import Path
import argparse
import datetime
import fcntl
import json
import os
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'implement-stage/fssdm_aligned'
BASE=ROOT/'results/fssdm_aligned_v1/cifar10'
WORK=BASE/'paired-seed-8342'
PRIV=ROOT/'results/cifar10_joint_fss_v1/continuation-20000'
PRIV_IMAGES=PRIV/'evaluation/test/selected-3342/seed-8342.npz'
PRIV_PROOF=PRIV/'pipeline/final-50k/selected-3342/evaluation-receipt.json'
KEY='official-3342'
SEED=8342
N=50000
METRICS='python'
sys.path[:0]=[str(ROOT),str(SOURCE)]


def now():return datetime.datetime.now().astimezone().isoformat()


def setup():
    global runner
    os.chdir(ROOT)
    import runner
    cfg=runner.setup('cifar10')
    cfg=dict(cfg,run_dir=str(WORK),final_n=N,final_seeds=[SEED])
    runner.SEED=SEED
    runner.freeze=freeze
    return cfg


def validate_privdm():
    from secure_diff_nas.io import read,sha
    from secure_diff_nas.cifar10_frozen import validate_manifest
    validate_manifest(PRIV/'final-50k-ready.json')
    meta=read(PRIV/'selected-3342/complete.json')
    summary=read(PRIV/'evaluation/test/selected-3342/mean.json')
    proof=read(PRIV_PROOF)
    if (meta['updates']!=20000 or meta['checkpoint_sha256']!=sha(meta['checkpoint'])
        or summary['checkpoint_sha256']!=meta['checkpoint_sha256']
        or summary['n']!=N or summary['seeds']!=[SEED]
        or proof['images_sha256']!=sha(PRIV_IMAGES)
        or proof['summary_sha256']!=sha(PRIV/'evaluation/test/selected-3342/mean.json')
        or proof['metrics_sha256']!=sha(PRIV_IMAGES.with_suffix('.metrics.json'))):
        raise ValueError('PrivDM seed-8342 evaluation provenance differs')
    return meta,summary,proof


def freeze(cfg):
    from secure_diff_nas.io import read,save,sha
    from secure_diff_nas.cifar10_frozen import validate_manifest
    # Keep the original aligned protocol, source and 9341 gate immutable.
    original_gate=validate_manifest(BASE/'frozen_manifest.json')
    meta=read(BASE/KEY/'complete.json');privmeta,summary,proof=validate_privdm()
    if meta['updates']!=20000 or meta['checkpoint_sha256']!=sha(meta['checkpoint']):
        raise ValueError('aligned FSSDM final weights differ')
    WORK.mkdir(parents=True,exist_ok=True)
    for name,target in [(KEY,BASE/KEY),('classifier.pt',BASE/'classifier.pt')]:
        link=WORK/name
        if not link.exists():link.symlink_to(target.resolve(),target_is_directory=target.is_dir())
        if link.resolve()!=target.resolve():raise ValueError('paired evaluation binding changed')
    files=[BASE/'frozen_manifest.json',BASE/'protocol.json',BASE/'config.yaml',BASE/KEY/'complete.json',
           PRIV/'final-50k-ready.json',PRIV/'selected-3342/complete.json',PRIV_PROOF,
           PRIV/'evaluation/test/selected-3342/mean.json',PRIV_IMAGES.with_suffix('.metrics.json'),
           Path(__file__).resolve(),Path(runner.__file__).resolve(),BASE/'classifier.pt',
           ROOT/'results/cifar10_joint_fss_v1/metric-reference/reference.json',
           ROOT/'results/cifar10_joint_fss_v1/metric-reference/cifar10-train-clean-features.npy']
    artifacts=dict(original_gate['artifacts']);artifacts.update({str(p.resolve()):sha(p) for p in files})
    gate=dict(checkpoints={KEY:meta['checkpoint_sha256']},artifacts=artifacts,n=N,seeds=[SEED],
              training_seeds=[3342],updates=20000,privdm_checkpoint_sha256=privmeta['checkpoint_sha256'],
              privdm_images_sha256=proof['images_sha256'],generation_ids='2000000000..2000049999',
              labels='index modulo ten; 5000 samples per class',
              scope='user-requested paired plaintext comparison; fixed weights; no selection or retraining',
              metric='Clean-FID/KID cifar10/train/clean; round_uint8',secure_measurement_repeated=False)
    path=WORK/'frozen_manifest.json'
    if path.exists() and read(path)!=gate:raise ValueError('paired seed-8342 gate changed')
    save(path,gate);save(WORK/'test_access.json',dict(manifest_sha256=sha(path)))
    return gate,meta


def compare(cfg):
    import numpy as np
    from secure_diff_nas.io import read,save,sha,table
    from secure_diff_nas.cifar10_frozen import validate_manifest
    gate=validate_manifest(WORK/'frozen_manifest.json')
    privmeta,privsummary,proof=validate_privdm()
    path=WORK/'evaluation/test'/KEY/f'seed-{SEED}.npz'
    summary=read(path.parent/'mean.json');metric=read(path.with_suffix('.metrics.json'))
    previous=read(PRIV_IMAGES.with_suffix('.metrics.json'))
    if (summary['n']!=N or summary['seeds']!=[SEED] or metric['images_sha256']!=sha(path)
        or summary['checkpoint_sha256']!=gate['checkpoints'][KEY]):raise ValueError('FSSDM paired evaluation is incomplete')
    for name in ['classifier_sha256','kid_reference_sha256','metric','image_quantization']:
        if metric[name]!=previous[name]:raise ValueError('metric definition differs: '+name)
    with np.load(path) as a,np.load(PRIV_IMAGES) as b:
        for name in ['generation_ids','labels','reference_indices','timesteps','previous_timesteps','seed']:
            if not np.array_equal(a[name],b[name]):raise ValueError('paired generation field differs: '+name)
        if (a['images'].shape!=(N,32,32,3) or b['images'].shape!=a['images'].shape
            or len(np.unique(a['generation_ids']))!=N
            or not np.array_equal(np.bincount(a['labels'],minlength=10),np.full(10,5000))):
            raise ValueError('image count/class balance differs')
    rows=[]
    for name,scores,digest in [('FSSDM-aligned',summary['metrics'],gate['checkpoints'][KEY]),
                               ('PrivDM',privsummary['metrics'],privmeta['checkpoint_sha256'])]:
        rows.append(dict(method=name,updates=20000,images=N,generation_seed=SEED,training_seed=3342,
                         fid=scores['fid_std'],kid=scores['kid'],class_accuracy_percent=100*scores['class_acc'],
                         checkpoint_sha256=digest))
    reference=rows[1];new=rows[0]
    delta=dict(fid_fssdm_minus_privdm=new['fid']-reference['fid'],
               kid_fssdm_minus_privdm=new['kid']-reference['kid'],
               accuracy_fssdm_minus_privdm_pp=new['class_accuracy_percent']-reference['class_accuracy_percent'])
    result=dict(rows=rows,differences=delta,paired_fields_verified=True,metric_definitions_verified=True,
                gate_sha256=sha(WORK/'frozen_manifest.json'),fssdm_images_sha256=sha(path),
                privdm_images_sha256=sha(PRIV_IMAGES),completed=now(),scope='plaintext quality only')
    save(WORK/'comparison.json',result);table(WORK/'comparison.csv',rows)
    lines=['| Method | Updates | Images | Seed | FID | KID | Accuracy (%) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['method']} | {row['updates']} | {row['images']} | {SEED} | {row['fid']:.6f} | {row['kid']:.8f} | {row['class_accuracy_percent']:.3f} |")
    (WORK/'comparison.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True);print(json.dumps(delta),flush=True)


def run(cfg):
    from secure_diff_nas.io import save
    from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);freeze(cfg)
        state=dict(status='running',started=now(),seed=SEED,images=N,gpu=2,completed=[])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',XLA_PYTHON_CLIENT_PREALLOCATE='false',
                 OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',XLA_FLAGS=COMPILER_FLAGS)
        try:
            for action in ['sample','score']:
                state.update(phase=action,updated=now());save(WORK/'status.json',state)
                interpreter=METRICS if action=='score' else sys.executable
                command=['taskset','-c','56-63',interpreter,'-u',str(Path(__file__).resolve()),action]
                with (WORK/(action+'.log')).open('a') as log:
                    print(now(),shlex.join(command),file=log,flush=True)
                    result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(action+' failed with exit '+str(result.returncode))
                state['completed'].append(action)
            compare(cfg);state.update(status='complete',completed_at=now());save(WORK/'status.json',state)
        except Exception as error:
            state.update(status='failed',error=str(error),updated=now());save(WORK/'status.json',state);raise


def main():
    cfg=setup();p=argparse.ArgumentParser();p.add_argument('action',choices=['launch','run','sample','score','compare']);a=p.parse_args()
    if a.action=='launch':
        memory=subprocess.check_output(['nvidia-smi','--id=2','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        if int(memory.strip())>=500:raise RuntimeError('GPU 2 is busy')
        WORK.mkdir(parents=True,exist_ok=True)
        command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'run'])
        command+=' > '+shlex.quote(str(WORK/'controller.log'))+' 2>&1'
        subprocess.run([str(ROOT/'bin/tmux'),'new-window','-d','-P','-t','fdm-cifar10-v1',
                        '-n','aligned-seed8342-50k','-c',str(ROOT),command],check=True)
    elif a.action in ['sample','score']:getattr(runner,a.action)(cfg)
    else:globals()[a.action](cfg)


if __name__=='__main__':main()
