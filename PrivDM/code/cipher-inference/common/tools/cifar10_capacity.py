"""Execute the formal RGB U-Net with authenticated SHARK and an independent Q24 reference."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from secure_diff_nas.cli import config
from secure_diff_nas.diffusion_schedule import load
from secure_diff_nas.io import read,save,sha


def prepare(cfg,work,count):
    from secure_diff_nas.datasets import validate_cifar_config
    validate_cifar_config(cfg)
    if (work/'fixture.json').exists():
        raise ValueError('fixture already prepared; use a fresh attempt directory')
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    from secure_diff_nas.model import Backbone,noise
    from export_weights import positions,write_tensors
    from fixed import enc
    bb=Backbone(cfg,require_checkpoint=False)
    params=bb.teacher.init(jax.random.PRNGKey(42),jnp.zeros((1,*bb.image_shape)),
                           jnp.array([801]),jnp.array([0]))['params']
    tensors={'/'.join(k):np.asarray(v) for k,v in flatten_dict(params).items()}
    checkpoint=cfg.get('_request_checkpoint')
    if checkpoint:
        with np.load(checkpoint) as pack: loaded={name:pack[name] for name in pack.files}
        if loaded.keys()!=tensors.keys() or any(loaded[k].shape!=tensors[k].shape for k in tensors):
            raise ValueError('request checkpoint differs from formal backbone')
        tensors=loaded
    weights=work/'weights';weights.mkdir(exist_ok=True)
    write_tensors(weights,tensors,sha(checkpoint) if checkpoint else 'random-initialization-seed-42-capacity-only')
    request_seed=int(cfg.get('_request_seed',20260304));label=int(cfg.get('_request_label',0))
    enc(np.asarray(noise(request_seed,[0],bb.image_shape))).astype('<i8').tofile(work/'input.i64')
    (np.eye(10,dtype='<i8')[label]*(1<<24)).tofile(work/'label.i64')
    manifest=load(cfg)
    times=manifest['student_timesteps'][:count]
    previous=(manifest['student_timesteps'][1:]+[0])[:count]
    alpha=np.asarray(manifest['alpha_bar'],np.float32)
    transition=np.asarray([[t,p,float(jnp.sqrt(1-alpha[t])),float(1/jnp.sqrt(alpha[t])),
                           float(jnp.sqrt(alpha[p])),float(jnp.sqrt(1-alpha[p]))] for t,p in zip(times,previous)])
    pos=positions(times,128)
    policy={'silu':'native','exp':'native','recip':'native','norm':'native'}
    with (work/'matched-policy.txt').open('w') as f:
        f.write(str(count)+'\n')
        for row,embedding in zip(transition,pos):
            f.write(' '.join(map(str,[int(row[0]),int(row[1]),*row[2:],*(['native']*16),*embedding]))+'\n')
    profile=read(cfg['profile_manifest'])
    if bb.summary['unet_source_sha256']!=profile['source_sha256']:
        raise ValueError('capacity model source differs from formal profile')
    if cfg['model']!=profile['model'] or sum(v.size for v in tensors.values())!=profile['parameter_elements']:
        raise ValueError('capacity instantiated parameters differ from the formal profile')
    sites=profile['nonlinear_sites']
    (work/'matched-geometry.txt').write_text(f'32 32 3 10 16 0.00001 {len(sites)}\n')
    with (work/'site-policy-steps.txt').open('w') as f:
        f.write(str(count)+'\n')
        for t in times:
            f.write(f'{t} {len(sites)}\n')
            for site in sorted(sites): f.write(site+' native native native native\n')
    if cfg.get('_request_policy') is not None:
        policies=cfg['_request_policy']
        if len(policies)!=count or any(set(row)!=set(sites) for row in policies):
            raise ValueError('request policy is incomplete')
        with (work/'site-policy-steps.txt').open('w') as f:
            f.write(str(count)+'\n')
            for t,local in zip(times,policies):
                f.write(f'{t} {len(sites)}\n')
                for site in sorted(sites):
                    row={**policy,**local[site]}
                    f.write(' '.join([site,*[row[name] for name in ('silu','exp','recip','norm')]])+'\n')
    np.savez(work/'sampler.npz',transitions=transition,position=pos)
    save(work/'fixture.json',{'kind':'checkpoint_request' if checkpoint else 'random_formal_topology_capacity_only','steps':count,
         'checkpoint_sha256':sha(checkpoint) if checkpoint else None,'noise_seed':request_seed,'class_label':label,
         'profile_sha256':sha(cfg['profile_manifest']),'schedule_sha256':manifest['schedule_sha256'],
         'input_sha256':sha(work/'input.i64'),'shape':[32,32,3],'groups':16,'epsilon':1e-5})


def payload_hashes(work):
    names=['fixture.json','weights/index.txt','input.i64','label.i64','matched-policy.txt',
           'matched-geometry.txt','site-policy-steps.txt','sampler.npz']
    names += ['weights/'+row.split()[1] for row in (work/'weights/index.txt').read_text().splitlines()]
    return {name:sha(work/name) for name in names}


def validate_sampler(cfg,work,count):
    rows=np.load(work/'sampler.npz')['transitions']
    manifest=load(cfg)
    expected_times=manifest['student_timesteps'][:count]
    expected_prev=(manifest['student_timesteps'][1:]+[0])[:count]
    if rows.shape!=(count,6) or not np.array_equal(rows[:,0],expected_times) or not np.array_equal(rows[:,1],expected_prev):
        raise ValueError('capacity sampler does not match the canonical timestep sequence')


def reference(work):
    from matched_reference import ReferenceNet
    from fixed import scale,Q
    net=ReferenceNet(work/'weights',groups=16,epsilon=1e-5,modern=True)
    policy=dict(silu='native',exp='native',recip='native',norm='native')
    x=np.fromfile(work/'input.i64',dtype='<i8').reshape(32,32,3)
    sampler=np.load(work/'sampler.npz')
    lines=iter((work/'site-policy-steps.txt').read_text().splitlines());next(lines)
    label=int(np.argmax(np.fromfile(work/'label.i64',dtype='<i8')))
    for i,(row,pos) in enumerate(zip(sampler['transitions'],sampler['position'])):
        t,sites=map(int,next(lines).split())
        local={}
        for _ in range(sites):
            site,*choices=next(lines).split();local[site]=dict(zip(('silu','exp','recip','norm'),choices))
        net.sites=local
        prediction=net.predict(x,pos,label,[policy]*4)
        clean=np.clip(scale(x-scale(prediction,row[2]),row[3]),-Q,Q)
        x=scale(clean,row[4])+scale(prediction,row[5])
        print('Q24 reference step',i+1,flush=True)
    x.astype('<i8').tofile(work/'expected.i64')


def execute(cfg,count):
    from run_case import run_roles,parse_measure
    from paired_storage import PairedStorage
    import shutil
    work=Path(cfg.get('_request_work',Path(cfg['run_dir'])/'secure'/f'capacity-v5-{count}'))
    work.mkdir(parents=True,exist_ok=True)
    if not (work/'fixture.json').exists(): prepare(cfg,work,count)
    validate_sampler(cfg,work,count)
    if not (work/'expected.i64').exists(): reference(work)
    binary=Path(cfg.get('_request_binary',ROOT/'build/cipher-cifar10-secure/benchmark-fdm'))
    if not (work/'benchmark-fdm').exists(): shutil.copy2(binary,work/'benchmark-fdm')
    if sha(work/'benchmark-fdm')!=sha(binary):
        raise ValueError('capacity executable changed; preserve this attempt and use a new attempt directory')
    rec={'kind':'cifar10_formal_capacity','steps':count,'binary_sha256':sha(binary),
         'status':'preparing','path':str(work.resolve()),'payload_sha256':payload_hashes(work)}
    words=sum(int(np.prod(list(map(int,line.split()[3:])))) for line in (work/'weights/index.txt').read_text().splitlines())
    geometry=(work/'matched-geometry.txt').read_text().split()
    client_input_words=int(np.prod(list(map(int,geometry[:3]))))+int(geometry[3])
    offset=max(0,(words-client_input_words)*8)
    bridge=Path(cfg['run_dir'])/'secure/key-bridge.json'
    if bridge.is_file():
        from bridge_storage import BridgePairedStorage
        store=BridgePairedStorage(work,offset,bridge)
    else:
        store=PairedStorage(work,offset)
    store.setup()
    try:
        run_roles(work.resolve(),['--matched','Cifar10-capacity','--seed','20260304'],int(os.environ.get('FDM_CAPACITY_PORT','43269')),rec,
                  [work/'server.dat',work/'client.dat'],store)
        actual=np.fromfile(work/'output.i64',dtype='<i8')
        expected=np.fromfile(work/'expected.i64',dtype='<i8')
        if actual.size!=3072 or expected.size!=3072: raise ValueError('incomplete RGB output')
        delta=max(abs(int(a)-int(b)) for a,b in zip(actual,expected))
        log=(work/'client.log').read_text(errors='replace').splitlines()
        sampler=np.load(work/'sampler.npz')
        declared=[f'step{i+1} t={int(row[0])} previous={int(row[1])}' for i,row in enumerate(sampler['transitions'])]
        if [line for line in log if line.startswith('step')]!=declared:
            raise ValueError('authenticated execution did not complete the declared DDIM schedule')
        rec.update(actual_steps=count,input_sha256=sha(work/'input.i64'),
                   output_sha256=sha(work/'output.i64'),reference_sha256=sha(work/'expected.i64'))
        rec.update(max_abs_lsb=delta,q24_full_output_equal=delta==0,output_elements=3072,
                   authenticated_receipts_pass=True,key_streams=store.receipts,
                   server=parse_measure(work/'server.log','request'),client=parse_measure(work/'client.log','request'))
        if delta: raise ValueError(f'authenticated RGB output differs by {delta} LSB')
        if payload_hashes(work)!=rec['payload_sha256']: raise ValueError('capacity payload changed during execution')
        rec['status']='pass'
        save(work/'complete.json',rec)
    finally:
        store.close()
    return rec


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=Path('secure_diff_nas/configs/cifar10_search.yaml'))
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();cfg=config(args.config)
    if args.prepare_only:
        for count in (1,5):
            work=Path(cfg['run_dir'])/'secure'/f'capacity-v5-{count}';work.mkdir(parents=True,exist_ok=True)
            prepare(cfg,work,count)
        return
    records=[]
    for count in (1,5):
        complete=Path(cfg['run_dir'])/'secure'/f'capacity-v5-{count}'/'complete.json'
        record=read(complete) if complete.exists() else execute(cfg,count)
        from secure_diff_nas.cifar10_receipts import validate_record
        validate_record(cfg,record,count)
        work=complete.parent
        fixture=read(work/'fixture.json')
        validate_sampler(cfg,work,count)
        if record.get('payload_sha256')!=payload_hashes(work): raise ValueError('capacity payload differs from measured request')
        if fixture['profile_sha256']!=sha(cfg['profile_manifest']) or fixture['schedule_sha256']!=load(cfg)['schedule_sha256']:
            raise ValueError('capacity fixture belongs to a different profile or schedule')
        binary=ROOT/'build/cipher-cifar10-secure/benchmark-fdm'
        if record.get('binary_sha256')!=sha(binary) or sha(work/'benchmark-fdm')!=sha(binary):
            raise ValueError('capacity receipt belongs to a different executable')
        actual=np.fromfile(work/'output.i64',dtype='<i8')
        expected=np.fromfile(work/'expected.i64',dtype='<i8')
        if actual.size!=3072 or not np.array_equal(actual,expected):
            raise ValueError('stored capacity output does not equal the full RGB Q24 reference')
        if record.get('output_sha256')!=sha(work/'output.i64') or record.get('reference_sha256')!=sha(work/'expected.i64'):
            raise ValueError('stored output or reference changed after the authenticated execution')
        if any(record.get(name)!=0 for name in ('dealer_exit','server_exit','client_exit')):
            raise ValueError('authenticated roles did not all exit successfully')
        if record.get('status')!='pass' or record.get('steps')!=count or record.get('output_elements')!=3072:
            raise ValueError('incomplete authenticated capacity receipt')
        records.append(record)
    save(cfg['secure_backend_manifest'],dict(dataset='cifar10',image_shape=[32,32,3],output_elements=3072,
         q24_full_output_equal=True,authenticated_receipts_pass=True,profile_sha256=sha(cfg['profile_manifest']),
         schedule_sha256=load(cfg)['schedule_sha256'],capacity_only=True,requests=records))


if __name__=='__main__':main()
