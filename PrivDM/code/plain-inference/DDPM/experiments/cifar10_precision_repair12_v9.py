"""Own-library precision repair: twelve pilots, then twelve matched S0 retrainings.

Historical implementations and artifacts are read-only. Local calibration errors
are proposal heuristics, not generation-quality measurements or security claims.
"""
from pathlib import Path
import argparse
import concurrent.futures
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'secure_diff_nas').is_dir())
BASE = ROOT/'results/cifar10_joint_fss_v1'
HISTORY = ROOT/'results/cifar10_local_replace_v1'
GRADIENT = ROOT/'results/cifar10_iterative_gradient_v4_20261206/round-01'
WORK = ROOT/'results/cifar10_precision_repair12_v9_20261208'
CONFIG = BASE/'deployment-runtime.yaml'
TRAIN = 'python'
METRICS = 'python'
FIELDS = ('online_s', 'comm_B', 'endpoint_calls', 'offline_s', 'key_B')
CAPS = (4000., 25e9, 45e6, 4500., 1100e9)
GPUS = [('0', 'GPU-REPLACE-WITH-YOUR-DEVICE'),
        ('1', 'GPU-REPLACE-WITH-YOUR-DEVICE'),
        ('2', 'GPU-REPLACE-WITH-YOUR-DEVICE'),
        ('4', 'GPU-REPLACE-WITH-YOUR-DEVICE')]
DIRECTIONS = {'activation': ((0,), (16, 32, 64)),
              'attention': ((1,), (2, 4, 8)),
              'norm': ((2,), (8, 16, 32)),
              'joint': ((0, 1, 2), (24, 48, 96))}
FLAGS = ('--xla_gpu_enable_triton_gemm=false --xla_gpu_triton_gemm_any=false '
         '--xla_gpu_experimental_enable_triton_heroless_priority_fusion=false')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def key_of(codes):
    return hashlib.sha256(json.dumps(codes, separators=(',', ':')).encode()).hexdigest()[:20]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup():
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ['FDM_CONFIG'] = str(CONFIG)


def prices(p):
    from secure_diff_nas.joint_fss_space import Space, Prices
    import numpy as np
    space = Space()
    anchor = read(BASE/'cost-anchor-fssdm.json')['metrics']
    cost = Prices(space, read(BASE/'new-prices.json'), [anchor[f] for f in FIELDS])
    cost.anchor += np.asarray(p['cost_model']['anchor_residual'])
    cost.budgets = np.asarray(CAPS)
    return space, cost


def calibration_errors(space):
    """Actual candidate arithmetic on frozen S0 calibration tensors, not test data."""
    import numpy as np
    from secure_diff_nas.joint_fss_space import CHOICES
    from secure_diff_nas.operators import Arithmetic
    specs = read(BASE/'operator_coefficients.json')
    specs['e_pow4'] = {'kind': 'pow4'}
    ops = Arithmetic(np)
    out = []
    with np.load(BASE/'calibration_activations.npz') as captured:
        for g, (sites, options) in enumerate(zip(space.sites, CHOICES)):
            rows = []
            for site in sites:
                name = site.replace('/groupnorm', '/variance') if g == 2 else site
                x = np.asarray(captured[name], np.float32)
                if g == 0:
                    target = x/(1+np.exp(-np.clip(x, -80, 80)))
                elif g == 1:
                    target = np.exp(x-x.max(-1, keepdims=True))
                    target /= target.sum(-1, keepdims=True)
                else:
                    x = x + 1e-5  # capture stores variance before epsilon
                    target = 1/np.sqrt(x)
                errors = []
                for op in options:
                    if g == 0:
                        y = np.maximum(x, 0) if op == 's_relu' else .5*x if op == 's_half' else ops.scalar(x, specs[op])
                    elif g == 2:
                        y = ops.table(x, specs[op])
                    elif op[0] == 'e_center1':
                        z = np.clip(x, -1, 1)
                        y = (1+.5*(z-z.mean(-1, keepdims=True)))/x.shape[-1]
                    elif op[0] == 'e_center2':
                        z = x-x.mean(-1, keepdims=True)
                        w = 1+z+.5*z*z
                        y = w*ops.table(w.mean(-1, keepdims=True), specs[f'r_secant_{x.shape[-1]}'])/x.shape[-1]
                    else:
                        y = ops.softmax(x, specs, *op)
                    value = float(np.mean((y-target)**2)/max(float(np.mean(target**2)), 1e-12))
                    if not np.isfinite(value):
                        raise ValueError('Nonfinite calibration error: '+site+str(op))
                    errors.append(value)
                rows.append(errors)
            # Captures pool timesteps; only the trajectory gradients are timestep-specific.
            out.append(np.broadcast_to(np.asarray(rows), (5, len(sites), len(options))).copy())
    return out


def project(space, cost, anchor, utility, groups, radius, excluded):
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import block_diag, csr_matrix, vstack
    from secure_diff_nas.joint_fss_space import CHOICES
    masks, changes = [], []
    for g, (valid, code, options) in enumerate(zip(space.valid, anchor, CHOICES)):
        hot = np.eye(len(options), dtype=bool)[code]
        masks.append((valid if g in groups else valid & hot).ravel())
        changes.append((~hot).ravel().astype(float))
    mask, change = np.concatenate(masks), np.concatenate(changes)
    one = block_diag([np.kron(np.eye(c.size), np.ones(len(o))) for c, o in zip(anchor, CHOICES)], format='csr')
    limits = .97*np.asarray(CAPS)
    delta = np.concatenate([np.broadcast_to(d, (5, *d.shape)).reshape(-1, 5) for d in cost.delta]).T
    blocks = [one, csr_matrix(delta/limits[:, None]), csr_matrix(change[None, :])]
    low = [*np.ones(one.shape[0]), *np.full(5, -np.inf), 1.]
    high = [*np.ones(one.shape[0]), *((limits-cost.anchor)/limits), float(radius)]
    # No-good cuts ensure twelve new, distinct tables, excluding all known old proposals.
    for codes in excluded:
        hot = np.concatenate([np.eye(len(o))[np.asarray(c)].ravel() for c, o in zip(codes, CHOICES)])
        if np.any((hot > 0) & ~mask):
            continue
        blocks.append(csr_matrix(hot[None, :]))
        low.append(-np.inf)
        high.append(one.shape[0]-1.)
    score = np.concatenate([u.ravel() for u in utility]) - 1e-7*change
    result = milp(-score, integrality=np.ones(len(score)), bounds=Bounds(0, mask.astype(float)),
                  constraints=LinearConstraint(vstack(blocks), np.asarray(low), np.asarray(high)),
                  options={'time_limit': 45., 'mip_rel_gap': .005})
    if result.x is None:
        raise RuntimeError('No feasible precision-repair candidate: '+result.message)
    codes, at = [], 0
    for c, options in zip(anchor, CHOICES):
        n = c.size*len(options)
        codes.append(result.x[at:at+n].reshape(*c.shape, len(options)).argmax(-1).astype(np.int32))
        at += n
    space.validate(codes)
    estimate = cost.discrete(codes)
    distance = sum(int((a != c).sum()) for a, c in zip(anchor, codes))
    if not 1 <= distance <= radius or np.any(estimate > limits+1e-3):
        raise ValueError('Projected table failed independent constraint verification')
    return [c.tolist() for c in codes], estimate.tolist(), distance, result.message


def register():
    setup()
    import numpy as np
    from secure_diff_nas.joint_fss_space import CHOICES
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK/'protocol.json').exists():
        guard()
        return
    q = read(GRADIENT/'protocol.json')
    anchor = [np.asarray(c, np.int32) for c in q['anchor_codes']]
    if key_of(q['anchor_codes']) != q['anchor_key']:
        raise ValueError('Gradient/architecture mismatch')
    if sha(q['previous_selected_final']['checkpoint']) != q['previous_selected_final']['checkpoint_sha256']:
        raise ValueError('Gradient/weights mismatch')
    space, cost = prices(q)
    errors = calibration_errors(space)
    old = read(ROOT/'results/cifar10_all33_adapt600_v6_20261207/protocol.json')['candidates']
    excluded = [q['anchor_codes'], *old.values()]
    candidates, labels, rows, gradient_files = {}, {}, [], []
    error_file = WORK/'calibration-errors.npz'
    np.savez(error_file, **{f'group-{g}': e for g, e in enumerate(errors)})
    for direction, (groups, radii) in DIRECTIONS.items():
        directory = GRADIENT/'sensitivity'/direction
        proof = read(directory/'complete.json')
        if proof['anchor_checkpoint_sha256'] != q['previous_selected_final']['checkpoint_sha256']:
            raise ValueError('Stale trajectory gradient '+direction)
        gradient_files.extend([directory/'complete.json', directory/'resume.npz'])
        with np.load(directory/'resume.npz') as pack:
            batches = int(pack['batches'])
            gradients = [pack[f'gradient-{g}']/float(2*batches) for g in range(3)]
        if batches != 128:
            raise ValueError('Incomplete trajectory gradient')
        for level, (blend, radius) in enumerate(zip((.25, .5, .75), radii), 1):
            utility = []
            for g, (grad, error, c) in enumerate(zip(gradients, errors, anchor)):
                gain = np.take_along_axis(grad, c[..., None], -1)-grad
                repair = np.take_along_axis(error, c[..., None], -1)-error
                gain /= max(float(np.max(np.abs(gain))), 1e-12)
                repair /= np.maximum(error.max(-1, keepdims=True), 1e-12)
                utility.append((1-blend)*gain+blend*repair)
            codes, estimate, distance, solver = project(space, cost, anchor, utility, groups, radius, excluded)
            key = key_of(codes)
            label = f'R{len(candidates)+1:02d}'
            candidates[key], labels[key] = codes, label
            excluded.append(codes)
            row = dict(label=label, key=key, direction=direction, level=level, local_error_weight=blend,
                       radius=radius, changed_decisions=distance, estimates=dict(zip(FIELDS, estimate)),
                       solver=solver, scope='proposal heuristic; generation quality unmeasured')
            rows.append(row)
            save(WORK/'proposal-progress.json', dict(count=len(rows), latest=row, updated=now()))
            print('NEW POLICY', label, direction, key, 'changes', distance, flush=True)
    p = copy.deepcopy(q)
    p.pop('global_protocol_sha256', None)
    p.update(version='own-library-calibration-precision-repair12-v9', candidates=candidates,
             keys=list(candidates), labels=labels, budgets=dict(zip(FIELDS, CAPS)), gpu_targets=GPUS,
             previous_selected='not-a-registered-candidate', pilot_weights_used=False,
             adaptation=dict(updates=600, seed=735593, source=q['previous_selected_final']['checkpoint_sha256']),
             formal_retrain=dict(candidates=12, updates=20000, initialization='common original-function student S0'),
             development=dict(n=5000, seed=27341, reference='Clean-FID/KID cifar10/train/clean'),
             generation_ids='400000000 + index; class index modulo ten',
             proposal_method=dict(gradient_source=str(GRADIENT), gradient_checkpoint=q['previous_selected_final']['checkpoint_sha256'],
                  calibration_source='frozen common-S0 operator captures, timesteps pooled',
                  gradient_timesteps='five independent timestep rows', directions=DIRECTIONS,
                  uses_fssdm_operators=False, old_proposals_excluded=True, preadaptation_loss_cutoff=None),
             phases=[['transition', 6000], ['image', 7500], ['terminal', 6500]], training_seed=3342,
             automatic_secure=False, automatic_final_evaluation=False,
             cost_scope='historical-backend estimates only; corrected-backend feasibility needs actual measurement')
    if len(p['keys']) != 12 or len(set(p['keys'])) != 12:
        raise ValueError('Expected twelve unique policies')
    if p['source_sha256'] != sha(p['source_checkpoint']) or p['source_sha256'] != p['aligned_fssdm_final']['source_sha256']:
        raise ValueError('Common S0 differs from aligned FSSDM')
    files = [Path(__file__).resolve(), CONFIG, GRADIENT/'protocol.json', error_file,
             BASE/'calibration_activations.npz', BASE/'operator_coefficients.json', BASE/'new-prices.json',
             BASE/'fair/cost-targets.json', BASE/'cost-anchor-fssdm.json', BASE/'classifier.pt',
             Path(p['source_checkpoint']), Path(p['previous_selected_final']['checkpoint']),
             Path(p['aligned_fssdm_final']['checkpoint']),
             ROOT/'implement-stage/cifar10_local_replace.py', ROOT/'implement-stage/cifar10_four_candidate_refit.py',
             ROOT/'results/cifar10_all33_adapt600_v6_20261207/protocol.json', *gradient_files]
    manifest = read(ROOT/'implement-stage/cifar10-code-manifest.json')
    p['artifacts'] = {str((ROOT/f).resolve()): digest for f, digest in manifest.items()}
    p['artifacts'].update({str(f.resolve()): sha(f) for f in files})
    save(WORK/'proposals.json', rows)
    save(WORK/'protocol.json', p)
    link = WORK/'classifier.pt'
    if not link.exists():
        link.symlink_to((BASE/'classifier.pt').resolve())
    guard()
    print('REGISTERED: 12 new policies; only own-library circuits; budgets checked; common S0 verified', flush=True)


def guard():
    setup()
    p = read(WORK/'protocol.json')
    changed = [f for f, digest in p['artifacts'].items() if sha(f) != digest]
    if changed:
        raise ValueError('Frozen input changed: '+repr(changed))
    return p


def checkpoint_record(p, key, step):
    if key == 'fssdm-aligned':
        if step != 20000:
            raise ValueError('Baseline is final 20k, not a pilot')
        meta = p['aligned_fssdm_final']
    else:
        path = WORK/'pilots'/key/'complete.json' if step == 600 else WORK/'checkpoints'/key/f'step-{step}.json'
        meta = read(path)
        if meta['codes'] != p['candidates'][key]:
            raise ValueError('Circuit/weight mismatch')
    if meta['updates'] != step or sha(meta['checkpoint']) != meta['checkpoint_sha256']:
        raise ValueError('Checkpoint binding failed')
    return meta


def worker(action, key, step):
    p = guard()
    if key not in p['candidates']:
        raise ValueError('Unregistered policy')
    if action == 'adapt':
        obj = load(ROOT/'implement-stage/cifar10_local_replace.py', 'repair_adaptation')
        obj.WORK, obj.runtime, obj.checkpoint_record = WORK, lambda final=False: guard(), checkpoint_record
        obj.adapt(key)
    else:
        obj = load(ROOT/'implement-stage/cifar10_four_candidate_refit.py', 'repair_formal')
        obj.WORK, obj.guard, obj.checkpoint_record = WORK, guard, checkpoint_record
        obj.N, obj.DEV_SEED = 5000, 27341
        if action == 'train':
            obj.train(key, 20000)
        elif action == 'sample':
            obj.sample(key, step)
        elif action == 'score':
            obj.score(key, step)


def environment(uuid):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                XLA_FLAGS=FLAGS, FDM_CONFIG=str(CONFIG))


def probe(gpu):
    index, uuid = gpu
    report = dict(index=index, uuid=uuid, time=now(), usable=False)
    try:
        q = subprocess.run(['nvidia-smi', '-i', uuid, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=10)
        report.update(smi_returncode=q.returncode, memory_used=q.stdout.strip())
        if q.returncode or not q.stdout.strip().isdigit() or int(q.stdout.strip()) >= 500:
            return report
        scripts = [('torch', METRICS, 'import torch; x=torch.ones(1,device="cuda"); torch.cuda.synchronize(); print("CUDA_WITNESS",x.item())'),
                   ('jax', TRAIN, 'import jax; import jax.numpy as j; d=jax.devices("gpu"); print("JAX_WITNESS",d,(j.ones(1)+1).block_until_ready())')]
        for name, python, script in scripts:
            q = subprocess.run([python, '-c', script], env=environment(uuid), capture_output=True, text=True, timeout=25)
            report[name] = dict(returncode=q.returncode, stdout=q.stdout[-800:], stderr=q.stderr[-1800:])
            if q.returncode:
                return report
        report['usable'] = True
    except Exception as exc:
        report['error'] = str(exc)
    return report


def run():
    p = guard()
    with (WORK/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='checking_cuda', started=now(), requested_gpus=GPUS,
                     completed_pilots=0, completed_formal=0, active_gpus=0, jobs={})
        mutex = threading.Lock()
        def record(key=None, **values):
            with mutex:
                if key is None:
                    state.update(values)
                else:
                    state['jobs'].setdefault(key, {}).update(values)
                state['updated'] = now()
                state['active_gpus'] = sum(v.get('status') == 'running' for v in state['jobs'].values())
                save(WORK/'status.json', state)

        def batch(stage, ordered):
            pending = list(ordered)
            rows = {}
            while pending:
                reports = list(concurrent.futures.ThreadPoolExecutor(max_workers=4).map(probe, GPUS))
                save(WORK/'gpu-preflight.json', dict(checked=now(), reports=reports))
                usable = [(r['index'], r['uuid']) for r in reports if r['usable']]
                if not usable:
                    record(status='waiting_for_cuda', phase=stage, pending=len(pending))
                    print(now(), stage, 'WAITING: GPU status visible, CUDA kernel witness failed; retry in 300 seconds', flush=True)
                    time.sleep(300)
                    continue
                wave = pending[:len(usable)]
                tasks = list(zip(wave, usable))
                def one(task):
                    key, gpu = task
                    record(key, status='running', phase=stage, gpu_index=gpu[0], gpu_uuid=gpu[1])
                    actions = ['adapt', 'sample', 'score'] if stage == 'pilot600' else ['train', 'sample', 'score']
                    step = 600 if stage == 'pilot600' else 20000
                    for action in actions:
                        log = WORK/'logs'/f'{stage}-{action}-{key}.log'
                        log.parent.mkdir(exist_ok=True)
                        slot = [i for i, x in enumerate(GPUS) if x[1] == gpu[1]][0]
                        cmd = ['taskset', '-c', f'{16*slot}-{16*slot+15}', METRICS if action == 'score' else TRAIN,
                               '-u', str(Path(__file__).resolve()), action, '--key', key, '--step', str(step)]
                        save(log.with_suffix('.launch.json'), dict(command=cmd, gpu=gpu, started=now()))
                        with log.open('a') as output:
                            process = subprocess.Popen(cmd, cwd=ROOT, env=environment(gpu[1]), stdout=output, stderr=subprocess.STDOUT)
                            record(key, action=action, pid=process.pid)
                            rc = process.wait()
                        if rc:
                            text = log.read_text(errors='replace')[-12000:]
                            infrastructure = any(s in text for s in ('CUDA', 'cuInit', 'NVIDIA', 'No visible GPU'))
                            record(key, status='waiting_for_cuda' if infrastructure else 'failed', error=f'{action} exit {rc}', log=str(log))
                            if infrastructure:
                                return key, None
                            raise RuntimeError(f'{key}: {action} failed; see {log}')
                    metric = read(WORK/'development'/str(step)/key/'images.metrics.json')
                    row = dict(label=p['labels'][key], key=key, fid=metric['fid_std'], kid=metric['kid'], accuracy=metric['class_acc'])
                    record(key, status='complete', phase=stage, result=row)
                    print(stage, row['label'], '| FID', row['fid'], '| KID', row['kid'], '| ACC', 100*row['accuracy'], flush=True)
                    return key, row
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                    for key, row in pool.map(one, tasks):
                        if row is not None:
                            pending.remove(key)
                            rows[key] = row
                            record(**{'completed_pilots' if stage == 'pilot600' else 'completed_formal': len(rows)})
                save(WORK/f'{stage}-results.json', list(rows.values()))
            return sorted(rows, key=lambda k: (rows[k]['fid'], rows[k]['kid'], -rows[k]['accuracy']))

        keys = batch('pilot600', p['keys'])
        save(WORK/'formal-order.json', dict(keys=keys, selection='all twelve; pilot FID controls queue order only'))
        batch('formal20000', keys)
        record(status='complete', phase='twelve matched formal retrainings and development evaluations complete')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['register', 'check', 'probe', 'run', 'adapt', 'train', 'sample', 'score'])
    ap.add_argument('--key')
    ap.add_argument('--step', type=int, default=20000)
    args = ap.parse_args()
    setup()
    if args.action == 'register':
        register()
    elif args.action == 'check':
        p = guard()
        import numpy as np
        space, cost = prices(p)
        for codes in p['candidates'].values():
            c = [np.asarray(x, np.int32) for x in codes]
            space.validate(c)
            assert np.all(cost.discrete(c) <= .97*np.asarray(CAPS)+1e-3)
        assert len(p['keys']) == 12 and p['source_sha256'] == p['aligned_fssdm_final']['source_sha256']
        assert p['phases'] == [['transition', 6000], ['image', 7500], ['terminal', 6500]]
        assert not p['pilot_weights_used']
        print('CHECK PASS: twelve new feasible own-library tables; independent S0 formal training; GPUs 0,1,2,4')
    elif args.action == 'probe':
        reports = list(concurrent.futures.ThreadPoolExecutor(max_workers=4).map(probe, GPUS))
        save(WORK/'gpu-preflight.json', dict(checked=now(), reports=reports))
        print(json.dumps(reports, indent=2))
    elif args.action == 'run':
        run()
    else:
        worker(args.action, args.key, args.step)
