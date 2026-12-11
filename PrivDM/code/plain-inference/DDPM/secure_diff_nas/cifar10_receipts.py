"""Validate retained authenticated capacity evidence before admitting CIFAR training."""
from pathlib import Path
import numpy as np
from .diffusion_schedule import load
from .io import read,sha


def validate_record(cfg,record,count):
    work=Path(record['path'])
    canonical=load(cfg)
    fixture=read(work/'fixture.json')
    if fixture['profile_sha256']!=sha(cfg['profile_manifest']) or fixture['schedule_sha256']!=canonical['schedule_sha256']:
        raise ValueError('capacity fixture profile/schedule mismatch')
    binary=Path(cfg.get('_request_binary','build/cipher-cifar10-secure/benchmark-fdm'))
    if record.get('binary_sha256')!=sha(binary) or sha(work/'benchmark-fdm')!=sha(binary):
        raise ValueError('capacity executable mismatch')
    bindings=record.get('payload_sha256',{})
    required={'fixture.json','weights/index.txt','input.i64','label.i64','matched-policy.txt',
              'matched-geometry.txt','site-policy-steps.txt','sampler.npz'}
    required.update('weights/'+row.split()[1] for row in (work/'weights/index.txt').read_text().splitlines())
    if set(bindings)!=required or any(sha(work/name)!=bindings[name] for name in required):
        raise ValueError('capacity payload changed or is incompletely bound')
    for name,value in {'status':'pass','steps':count,'actual_steps':count,'output_elements':3072,
                       'q24_full_output_equal':True,'authenticated_receipts_pass':True}.items():
        if record.get(name)!=value: raise ValueError(f'invalid capacity field {name}')
    if any(record.get(name)!=0 for name in ('dealer_exit','server_exit','client_exit')):
        raise ValueError('an authenticated role failed')
    streams=record.get('key_streams',[])
    if len(streams)!=2 or any(r.get('verified') is not True or r.get('logical_B',0)<=0 or
                              r.get('logical_B')!=r.get('replayed_B') for r in streams):
        raise ValueError('authenticated key stream verification missing')
    rows=np.load(work/'sampler.npz')['transitions']
    times=canonical['student_timesteps'][:count]
    previous=(canonical['student_timesteps'][1:]+[0])[:count]
    if rows.shape!=(count,6) or not np.array_equal(rows[:,0],times) or not np.array_equal(rows[:,1],previous):
        raise ValueError('incorrect capacity trajectory')
    expected_logs=[f'step{i+1} t={t} previous={p}' for i,(t,p) in enumerate(zip(times,previous))]
    if [line for line in (work/'client.log').read_text().splitlines() if line.startswith('step')]!=expected_logs:
        raise ValueError('incomplete authenticated trajectory logs')
    actual=np.fromfile(work/'output.i64',dtype='<i8');expected=np.fromfile(work/'expected.i64',dtype='<i8')
    if actual.size!=3072 or not np.array_equal(actual,expected): raise ValueError('RGB output mismatch')
    if record.get('output_sha256')!=sha(work/'output.i64') or record.get('reference_sha256')!=sha(work/'expected.i64'):
        raise ValueError('capacity output changed after measurement')


def validate_manifest(cfg,manifest):
    records=manifest.get('requests',[])
    if len(records)!=2 or [r.get('steps') for r in records]!=[1,5]:
        raise ValueError('both single-step and full five-step capacity receipts are required')
    for count,record in zip((1,5),records): validate_record(cfg,record,count)
