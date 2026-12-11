"""Reviewed recovery of an offline-only transport failure; never retrain models."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'implement-stage/fssdm_aligned'
OUT=ROOT/'results/fssdm_aligned_v1/cifar10'
PROOF=OUT/'pipeline/secure-transport-recovery-20261205.json'
sys.path[:0]=[str(ROOT),str(SOURCE)]


def now():return datetime.datetime.now().astimezone().isoformat()


def prepare():
    import runner
    cfg=runner.setup('cifar10');runner.validate_protocol(cfg)
    from secure import payload
    from secure_diff_nas.cifar10_frozen import validate_manifest
    from secure_diff_nas.io import read,sha,save
    validate_manifest(OUT/'frozen_manifest.json')
    transport=read(OUT.parent/'scratch-transport-repair-20261205.json')
    if not transport.get('verified') or transport['bytes']!=512*(1<<20):raise ValueError('full-block repaired transport is not verified')
    if PROOF.exists():
        proof=read(PROOF)
        if payload(OUT/'secure/full-five-step')!=proof['payload_sha256']:raise ValueError('recovery payload changed')
        return
    status=read(OUT/'pipeline/status.json');work=OUT/'secure/full-five-step'
    if status['status']!='failed' or status['phase']!='secure':raise ValueError('only a failed secure stage can be recovered')
    for item in Path('/proc').iterdir():
        if not item.name.isdigit():continue
        try:comm=(item/'comm').read_text().strip()
        except OSError:continue
        if comm=='benchmark-fdm':raise RuntimeError('another secure role is active')
    record=read(work/'record.json');error=(OUT/'pipeline/secure.log').read_text(errors='replace')
    if record['status']!='offline' or record.get('online_started') or 'Connection refused' not in error:
        raise ValueError('failure is not the reviewed offline-only transport failure')
    if (work/'output.i64').exists() or any((work/name).exists() for name in ('server.log','client.log','complete.json')):
        raise ValueError('online evidence exists; recovery requires a separate review')
    expected_payload=payload(work)
    if expected_payload!=record['payload_sha256']:raise ValueError('failed request payload no longer matches its binding')
    reference_sha=sha(work/'expected.i64')
    archive=OUT/'secure/failed-offline-20261205-191311'
    if archive.exists():raise ValueError('failed-attempt archive already exists')
    if work.resolve().parent!=(OUT/'secure').resolve() or archive.resolve().parent!=(OUT/'secure').resolve():
        raise ValueError('attempt archive would leave its authorized result directory')
    log_sha=sha(OUT/'pipeline/secure.log')
    work.rename(archive);work.mkdir()
    shutil.copytree(archive/'weights',work/'weights')
    for name in ['fixture.json','input.i64','label.i64','matched-policy.txt','site-policy-steps.txt',
                 'sampler.npz','matched-geometry.txt','expected.i64']:
        shutil.copy2(archive/name,work/name)
    if payload(work)!=expected_payload or sha(work/'expected.i64')!=reference_sha:
        raise ValueError('reused frozen payload is not byte-identical')
    proof=dict(prepared=now(),failed_attempt=str(archive),new_attempt=str(work),
               prior_request_start=record['started'],prior_online_phase_started=False,
               reason='offline SSH scratch transport disconnected; online roles never started',
               failed_secure_log_sha256=log_sha,payload_sha256=expected_payload,
               expected_reference_sha256=reference_sha,transport_receipt=transport,
               recovery_script_sha256=sha(Path(__file__).resolve()),
               fresh_preprocessing_required=True,training_or_scoring_repeated=False,
               authentication_failure_retried=False,automatic_actual_request_retry=False)
    save(PROOF,proof)
    save(archive/'recovery-location.json',dict(original_path=str(work),archived_path=str(archive),
         preserved_record_sha256=sha(archive/'record.json'),reason=proof['reason']))
    print('preserved failed attempt and verified identical model/input/reference payload',flush=True)


def run():
    import runner
    cfg=runner.setup('cifar10');runner.validate_protocol(cfg)
    from secure_diff_nas.io import read,save,sha
    proof=read(PROOF);status=read(OUT/'pipeline/status.json')
    if (OUT/'secure/full-five-step/record.json').exists():raise ValueError('new actual attempt already started; do not retry automatically')
    status.update(status='running',phase='secure',updated=now(),recovery=proof)
    status.pop('error',None);save(OUT/'pipeline/status.json',status)
    env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    command=['taskset','-c','48-55',sys.executable,'-u',str(SOURCE/'runner.py'),'secure','--dataset','cifar10']
    with (OUT/'pipeline/secure-after-transport-repair.log').open('w') as log:
        print(now(),shlex.join(command),file=log,flush=True)
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        status.update(status='failed',error='recovered secure request exited '+str(result.returncode),updated=now())
        save(OUT/'pipeline/status.json',status);raise RuntimeError(status['error'])
    complete=read(OUT/'secure/full-five-step/complete.json')
    if complete['status']!='pass' or complete['max_abs_lsb']!=0 or not complete['q24_full_output_equal']:
        raise ValueError('recovered secure request did not pass its complete-output check')
    status.update(status='complete',completed=['train','sample','score','secure'],completed_at=now(),updated=now())
    status['recovery']['complete_receipt_sha256']=sha(OUT/'secure/full-five-step/complete.json')
    save(OUT/'pipeline/status.json',status)
    print('corrected CIFAR FSSDM complete; full output equals its Q24 reference',flush=True)


def main():
    os.chdir(ROOT);p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','launch']);a=p.parse_args()
    if a.action=='launch':
        prepare()
        command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'run'])
        command+=' > '+shlex.quote(str(OUT/'pipeline/secure-recovery-controller.log'))+' 2>&1'
        subprocess.run([str(ROOT/'bin/tmux'),'new-window','-d','-P','-t','fdm-cifar10-v1',
                        '-n','aligned-cifar-secure-recovery','-c',str(ROOT),command],check=True)
    else:globals()[a.action]()


if __name__=='__main__':main()
