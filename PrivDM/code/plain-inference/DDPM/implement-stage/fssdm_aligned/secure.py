"""A single complete authenticated request per newly retrained baseline.

The per-request exact Q24 comparison is part of measuring the real protocol, not
the cancelled large-image Q24 quality study or a separate preflight experiment.
"""
from pathlib import Path
import fcntl
import os
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'implement-stage/fssdm_aligned'
BASE=ROOT/'results/fssdm_aligned_v1'
sys.path[:0]=[str(ROOT),str(ROOT/'tools/cipher')]


def build(cfg):
    from secure_diff_nas.io import save,sha,read
    directory=BASE/'build'/cfg['dataset'];directory.mkdir(parents=True,exist_ok=True)
    binary=directory/'benchmark-fdm';proof=directory/'build.json'
    sources=[ROOT/'tools/cipher'/name for name in ('bench.cpp','matched.hpp','operators.hpp','tables.hpp','measure.hpp','prepare_backend.py')]
    sources += [SOURCE/'secure.py',Path(cfg['operator_coefficients'])]
    binding={str(p.resolve()):sha(p) for p in sources}
    if proof.exists():
        rec=read(proof)
        if rec['sources']!=binding or rec['binary_sha256']!=sha(binary):raise ValueError('aligned binary changed')
        return binary
    header=(ROOT/'tools/cipher/matched.hpp').read_text()
    match='    void load() {\n'
    if header.count(match)!=1:raise ValueError('matched loader changed')
    (directory/'matched.hpp').write_text(header.replace(match,match+'        study_correct_norm_scale=true; // Independent of legacy/modern sampling geometry.\n'))
    shutil.copy2(ROOT/'tools/cipher/bench.cpp',directory/'bench.cpp')
    subprocess.run([sys.executable,str(ROOT/'tools/cipher/prepare_backend.py'),str(directory)],check=True,cwd=ROOT)
    translation=directory/'ddpm-instrumented.inc'
    text=translation.read_text();needle='double upper = (double)cols;'
    if text.count(needle)!=1:raise ValueError('native reciprocal range selector changed')
    translation.write_text(text.replace(needle,'double upper = std::ldexp(1.0,39); // Full positive signed-Q24 range.'))
    vendor=ROOT/'upstream/FSSDM/code/cipher-inference/DDPM2';prefix=Path.home()/'miniconda3/envs/shark'
    lib=ROOT/'build/cifar10-shark-host'
    command=['/usr/bin/g++','-std=gnu++2a','-O3','-DNDEBUG','-march=native','-maes','-fopenmp',
             '-Wno-ignored-attributes','-Wno-deprecated-declarations','-DFDM_MATCHED',
             '-I'+str(directory),'-I'+str(ROOT/'tools/cipher'),'-I'+str(vendor/'benchmarks'),
             '-I'+str(vendor/'include'),'-I'+str(vendor/'ext/cryptoTools'),'-I'+str(prefix/'include/eigen3'),
             str(directory/'bench.cpp'),str(lib/'libshark.a'),str(lib/'ext/cryptoTools/libcryptoTools.a'),'-o',str(binary)]
    subprocess.run(command,check=True,cwd=ROOT)
    save(proof,dict(sources=binding,binary_sha256=sha(binary),
         shark_library_sha256=sha(lib/'libshark.a'),corrected_beaver=True,corrected_norm_scale=True))
    return binary


def prepare(cfg,work):
    import jax.numpy as jnp
    import numpy as np
    from secure_diff_nas.io import read,save,sha
    from secure_diff_nas.model import Backbone,noise
    from export_weights import write_tensors,positions
    from fixed import enc
    meta=read(Path(cfg['run_dir'])/'official-3342/complete.json')
    checkpoint=Path(meta['checkpoint'])
    if meta['checkpoint_sha256']!=sha(checkpoint):raise ValueError('aligned checkpoint changed')
    if (work/'fixture.json').exists():
        if read(work/'fixture.json')['checkpoint_sha256']!=meta['checkpoint_sha256']:raise ValueError('secure checkpoint differs')
        return
    bb=Backbone(cfg,require_checkpoint=False)
    with np.load(checkpoint) as pack:tensors={name:pack[name] for name in pack.files}
    if sum(v.size for v in tensors.values())!=bb.summary['parameter_elements']:raise ValueError('secure parameter count differs')
    weights=work/'weights';weights.mkdir(exist_ok=True)
    write_tensors(weights,tensors,sha(checkpoint))
    enc(np.asarray(noise(20260304,[0],bb.image_shape))).astype('<i8').tofile(work/'input.i64')
    (np.eye(10,dtype='<i8')[0]*(1<<24)).tofile(work/'label.i64')
    times=[801,601,401,201,1];previous=times[1:]+[0];alpha=bb.alpha
    rows=np.asarray([[t,p,float(jnp.sqrt(1-alpha[t])),float(1/jnp.sqrt(alpha[t])),
                      float(jnp.sqrt(alpha[p])),float(jnp.sqrt(1-alpha[p]))] for t,p in zip(times,previous)])
    pos=positions(times,bb.args['base_channels'])
    with (work/'matched-policy.txt').open('w') as stream:
        stream.write('5\n')
        for row,embedding in zip(rows,pos):
            stream.write(' '.join(map(str,[int(row[0]),int(row[1]),*row[2:],*(['native']*16),*embedding]))+'\n')
    profile=read(cfg['profile_manifest']);sites=profile.get('events',profile.get('nonlinear_sites'))
    if len(sites)!=(125 if cfg['dataset']=='cifar10' else 100):raise ValueError('incomplete full-model policy')
    with (work/'site-policy-steps.txt').open('w') as stream:
        stream.write('5\n')
        for t in times:
            stream.write(f'{t} {len(sites)}\n')
            for site in sorted(sites):stream.write(site+' native native native native\n')
    groups=int(bb.args['num_groups']);epsilon=float(cfg['group_epsilon'])
    if cfg['dataset']=='cifar10':
        (work/'matched-geometry.txt').write_text(f'32 32 3 10 {groups} {epsilon} {len(sites)}\n')
    # No MNIST geometry file: the released legacy padding/resampling stays intact.
    np.savez(work/'sampler.npz',transitions=rows,position=pos)
    save(work/'fixture.json',dict(dataset=cfg['dataset'],steps=5,checkpoint_sha256=sha(checkpoint),
         shape=list(bb.image_shape),groups=groups,epsilon=epsilon,correct_norm_scale=True,
         noise_seed=20260304,class_label=0,profile_sha256=sha(cfg['profile_manifest']),
         input_sha256=sha(work/'input.i64')))


def reference(cfg,work):
    import numpy as np
    from matched_reference import ReferenceNet
    import fixed
    from fixed import normalize,scale,Q,enc,mul
    original_reciprocal=fixed.reciprocal
    def aligned_reciprocal(x,cols,kind):
        if kind!='native':return original_reciprocal(x,cols,kind)
        t=np.maximum(x,enc(1e-6));factor=np.full_like(t,Q)
        for _ in range(38):
            choose=t>=2*Q
            factor=np.where(choose,scale(factor,.5),factor)
            t=np.where(choose,scale(t,.5),t)
        r0=enc(1.4081226750014004)+scale(t,-.4766499506046734)
        return mul(mul(r0,2*Q-mul(t,r0)),factor)
    fixed.reciprocal=aligned_reciprocal
    from secure_diff_nas.io import read
    fixture=read(work/'fixture.json')
    net=ReferenceNet(work/'weights',groups=fixture['groups'],epsilon=fixture['epsilon'],modern=cfg['dataset']=='cifar10')
    # Correct range scaling is independent of padding/resampling conventions.
    def norm(x,name,policy):
        policy=net.sites.get(name+'/groupnorm',policy)
        return normalize(x,policy['norm'],net.p[name+'/scale'],net.p[name+'/bias'],net.groups,net.epsilon,True)
    net.norm=norm
    x=np.fromfile(work/'input.i64',dtype='<i8').reshape(fixture['shape'])
    sampler=np.load(work/'sampler.npz');policy=dict(silu='native',exp='native',recip='native',norm='native')
    lines=iter((work/'site-policy-steps.txt').read_text().splitlines());next(lines)
    for i,(row,pos) in enumerate(zip(sampler['transitions'],sampler['position'])):
        t,count=map(int,next(lines).split());net.sites={}
        for _ in range(count):
            site,*choices=next(lines).split();net.sites[site]=dict(zip(('silu','exp','recip','norm'),choices))
        prediction=net.predict(x,pos,0,[policy]*4)
        clean=np.clip(scale(x-scale(prediction,row[2]),row[3]),-Q,Q)
        x=scale(clean,row[4])+scale(prediction,row[5])
        print('request Q24 reference step',i+1,'t',t,flush=True)
    x.astype('<i8').tofile(work/'expected.i64')


def payload(work):
    from secure_diff_nas.io import sha
    files=['fixture.json','weights/index.txt','weights/checkpoint.sha256','input.i64','label.i64',
           'matched-policy.txt','site-policy-steps.txt','sampler.npz']
    if (work/'matched-geometry.txt').exists():files.append('matched-geometry.txt')
    files += ['weights/'+row.split()[1] for row in (work/'weights/index.txt').read_text().splitlines()]
    return {name:sha(work/name) for name in files}


def other_secure_work():
    # The existing campaign does not take our new lock. Wait for that controller
    # to exit as well as its children, preventing a gap between old requests from
    # being mistaken for a free measurement slot.
    active=[]
    for item in Path('/proc').iterdir():
        if not item.name.isdigit() or int(item.name)==os.getpid():continue
        try:parts=(item/'cmdline').read_bytes().split(b'\0')
        except (OSError,ProcessLookupError):continue
        if b'secure_diff_nas.cifar10_campaign' in parts or any(p.endswith(b'/benchmark-fdm') for p in parts):
            active.append(int(item.name))
    return active


def execute(cfg):
    import numpy as np
    from secure_diff_nas.io import read,save,sha
    from secure_diff_nas.cifar10_frozen import validate_manifest
    from run_case import run_roles,parse_measure
    from bridge_storage import BridgePairedStorage
    out=Path(cfg['run_dir']);validate_manifest(out/'frozen_manifest.json')
    work=out/'secure/full-five-step';work.mkdir(parents=True,exist_ok=True)
    if (work/'complete.json').exists():
        rec=read(work/'complete.json')
        if rec['status']!='pass' or rec['payload_sha256']!=payload(work) or rec['output_sha256']!=sha(work/'output.i64'):
            raise ValueError('completed aligned secure request changed')
        return
    binary=build(cfg);prepare(cfg,work)
    if not (work/'expected.i64').exists():reference(cfg,work)
    with (BASE/'secure-measurement.lock').open('a') as lock:
        save(work/'queue.json',dict(status='waiting_serial_secure_slot',reason='avoid overlapping original campaign and new dataset timings'))
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            active=other_secure_work()
            if not active:break
            save(work/'queue.json',dict(status='waiting_original_campaign',active_pids=active))
            print('waiting for existing secure campaign',active,flush=True);time.sleep(30)
        save(work/'queue.json',dict(status='running',started=time.strftime('%FT%T%z')))
        if (work/'record.json').exists():raise RuntimeError('a prior actual authenticated attempt exists; inspect before retrying')
        shutil.copy2(binary,work/'benchmark-fdm')
        words=sum(int(np.prod(list(map(int,row.split()[3:])))) for row in (work/'weights/index.txt').read_text().splitlines())
        fixture=read(work/'fixture.json');elements=int(np.prod(fixture['shape']))
        bridge=ROOT/'results/cifar10_joint_fss_v1/secure/key-bridge.json'
        store=BridgePairedStorage(work,max(0,(words-elements-10)*8),bridge)
        rec=dict(kind='fssdm_aligned_'+cfg['dataset'],steps=5,status='preparing',
                 checkpoint_sha256=fixture['checkpoint_sha256'],binary_sha256=sha(binary),
                 payload_sha256=payload(work),path=str(work),correct_norm_scale=True)
        store.setup()
        try:
            port=43669 if cfg['dataset']=='mnist' else 43769
            name='FairDDPM-FSSDMAligned' if cfg['dataset']=='mnist' else 'Cifar10-FSSDMAligned'
            run_roles(work.resolve(),['--matched',name,'--seed','20260304'],port,rec,
                      [work/'server.dat',work/'client.dat'],store)
            actual=np.fromfile(work/'output.i64',dtype='<i8');expected=np.fromfile(work/'expected.i64',dtype='<i8')
            if actual.size!=elements or expected.size!=elements:raise ValueError('incomplete secure output')
            delta=max(abs(int(a)-int(b)) for a,b in zip(actual,expected))
            if delta:raise ValueError('secure output differs from corresponding Q24 reference: '+str(delta)+' LSB')
            rows=np.load(work/'sampler.npz')['transitions']
            declared=[f'step{i+1} t={int(row[0])} previous={int(row[1])}' for i,row in enumerate(rows)]
            actual_steps=[row for row in (work/'client.log').read_text(errors='replace').splitlines() if row.startswith('step')]
            if declared!=actual_steps:raise ValueError('incomplete five-step secure execution')
            if payload(work)!=rec['payload_sha256']:raise ValueError('secure request payload changed')
            if any(rec.get(name)!=0 for name in ('dealer_exit','server_exit','client_exit')):raise ValueError('authenticated role failed')
            rec.update(status='pass',actual_steps=5,max_abs_lsb=0,q24_full_output_equal=True,
                       output_elements=elements,authenticated_receipts_pass=True,key_streams=store.receipts,
                       server=parse_measure(work/'server.log','request'),client=parse_measure(work/'client.log','request'),
                       output_sha256=sha(work/'output.i64'),reference_sha256=sha(work/'expected.i64'))
            save(work/'complete.json',rec)
            print('authenticated full five-step request completed',cfg['dataset'],flush=True)
        finally:store.close()
