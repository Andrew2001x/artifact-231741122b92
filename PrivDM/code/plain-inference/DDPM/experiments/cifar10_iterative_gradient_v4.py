"""Sequential trust-region circuit search with refreshed architecture/weight gradients."""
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
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'secure_diff_nas').is_dir())
BASE = ROOT / 'results/cifar10_joint_fss_v1'
HISTORY = ROOT / 'results/cifar10_local_replace_v1'
WORK = ROOT / 'results/cifar10_iterative_gradient_v4_20261206'
LOCAL_SOURCE = ROOT / 'implement-stage/cifar10_local_replace_b4000_wide_v3.py'
REFIT_SOURCE = ROOT / 'implement-stage/cifar10_four_candidate_refit.py'
GPUS = (1, 2, 3, 4)
METRICS = 'python'
FIELDS = ('online_s', 'comm_B', 'endpoint_calls', 'offline_s', 'key_B')
BUDGETS = (4000., 25e9, 45e6, 4500., 1100e9)
SCHEDULE = {'activation': {32: 4, 64: 8, 128: 16},
            'norm': {32: 4, 64: 8, 128: 16},
            'attention': {32: 1, 64: 2, 128: 3},
            'joint': {32: 8, 64: 16, 128: 24}}
DIRECTIONS = tuple(SCHEDULE)
MAX_ROUNDS = 3


def now():
    return datetime.datetime.now().astimezone().isoformat()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def setup():
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ['FDM_CONFIG'] = str(BASE / 'deployment-runtime.yaml')
    from secure_diff_nas.cli import config
    return config(BASE / 'deployment-runtime.yaml')


def key_of(codes):
    return hashlib.sha256(json.dumps(codes, separators=(',', ':')).encode()).hexdigest()[:20]


def register():
    setup()
    import numpy as np
    from secure_diff_nas.io import read, save, sha
    local = module(LOCAL_SOURCE, 'frozen_wide_register')
    parent = local.guard()
    space, price = local.costs(parent)
    prior = read(HISTORY / 'protocol.json')
    roster = read(HISTORY / 'local-roster.json')['candidates']
    starts = []
    for key, codes in roster.items():
        meta_path = HISTORY / 'checkpoints' / key / 'step-20000.json'
        metrics_path = HISTORY / 'development/20000' / key / 'images.metrics.json'
        if not meta_path.exists() or not metrics_path.exists():
            continue
        meta, metric = read(meta_path), read(metrics_path)
        if (meta['source_sha256'] != prior['source_sha256'] or meta['seed'] != 3342
                or meta['updates'] != 20000 or prior['phases'] != parent['phases']
                or meta['protocol_sha256'] != sha(HISTORY / 'protocol.json')):
            raise ValueError('Historical initialization or training recipe differs')
        if meta['codes'] != codes or sha(meta['checkpoint']) != meta['checkpoint_sha256']:
            raise ValueError('Historical checkpoint identity differs')
        if metric['n'] != 5000 or metric['seed'] != 27341:
            raise ValueError('Historical development protocol differs')
        cost = price.discrete([np.asarray(c) for c in codes])
        if np.all(cost <= .97 * np.asarray(BUDGETS)):
            starts.append(dict(key=key, codes=codes, checkpoint=meta,
                 metric=metric, meta_path=str(meta_path), metric_path=str(metrics_path)))
    if not starts:
        raise ValueError('No previously validated PrivDM checkpoint fits the new budgets')
    starts.sort(key=lambda x: (x['metric']['fid_std'], x['metric']['kid'], -x['metric']['class_acc']))
    initial = starts[0]
    artifacts = dict(parent['artifacts'])
    files = [Path(__file__).resolve(), LOCAL_SOURCE, REFIT_SOURCE,
             HISTORY / 'protocol.json', HISTORY / 'local-roster.json']
    for item in starts:
        files += [Path(item['meta_path']), Path(item['metric_path']), Path(item['checkpoint']['checkpoint'])]
    artifacts.update({str(path.resolve()): sha(path) for path in files})
    p = dict(version='sequential-current-policy-weight-gradient-v4',
         template=parent, artifacts=artifacts, initial=initial,
         historical_starts=starts, budgets=dict(zip(FIELDS, BUDGETS)),
         internal_budget_fraction=.97, rounds=MAX_ROUNDS, radius_schedule=SCHEDULE,
         gradient=dict(batches=128, trajectories_per_batch=2,
              weight_source='accepted current architecture checkpoint; refreshed every accepted round',
              objective='normalized five-step trajectory MSE + 0.25 terminal L1'),
         probe=dict(trajectories=32, maximum_loss_ratio=1.02,
              scope='independent draw from training teacher cache, not a held-out quality test'),
         adaptation=dict(updates=600, incumbent_control=True,
              initialization='same current accepted weights for every candidate in a round'),
         acceptance=dict(rule='all three development metrics nonworsening; at least one strict improvement',
              no_improvement='retain current architecture AND weights', historical_incumbent_retained=True),
         development=dict(n=5000, seed=27341),
         automatic_retraining=True, formal_updates=20000, formal_seed=3342,
         formal_initialization='common S0, not search-adapted weights',
         formal_phases=[['transition', 6000], ['image', 7500], ['terminal', 6500]],
         automatic_final_50000=False, automatic_secure=False,
         cost_scope='historical-backend shape-specific estimates; corrected-backend secure validation pending',
         historical_test_exposed=True)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'protocol.json'
    if path.exists() and read(path) != p:
        raise ValueError('Iterative protocol changed after registration')
    save(path, p)
    print('Registered current-architecture gradient search', initial['key'],
          'initial development FID', initial['metric']['fid_std'], flush=True)


def guard():
    setup()
    from secure_diff_nas.io import read, sha
    p = read(WORK / 'protocol.json')
    changed = [name for name, digest in p['artifacts'].items() if sha(name) != digest]
    if changed:
        raise ValueError('Frozen iterative input changed: ' + repr(changed))
    return p


def folder_of(stage):
    return WORK / stage


def prepare_folder(folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = (BASE / 'classifier.pt').resolve()
    link = folder / 'classifier.pt'
    if not link.exists():
        try:
            link.symlink_to(target)
        except FileExistsError:
            pass
    if link.resolve() != target:
        raise ValueError('Classifier link differs')


def stage_protocol(stage):
    from secure_diff_nas.io import read, sha
    global_protocol = guard()
    q = read(folder_of(stage) / 'protocol.json')
    if q['global_protocol_sha256'] != sha(WORK / 'protocol.json'):
        raise ValueError('Stage/global protocol mismatch')
    meta = q['previous_selected_final']
    if sha(meta['checkpoint']) != meta['checkpoint_sha256']:
        raise ValueError('Current accepted weight identity differs')
    if key_of(q['anchor_codes']) != q['anchor_key']:
        raise ValueError('Current accepted architecture identity differs')
    if q['budgets'] != global_protocol['budgets']:
        raise ValueError('Stage budget mismatch')
    return q


def runtime(stage):
    from secure_diff_nas.io import read
    q = stage_protocol(stage)
    path = folder_of(stage) / 'local-roster.json'
    q['candidates'] = dict(read(path)['candidates']) if path.exists() else {}
    q['candidates'][q['anchor_key']] = q['anchor_codes']
    return q


def checkpoint_record(stage, q, key, step):
    from secure_diff_nas.io import read, sha
    folder = folder_of(stage)
    if key == 'fssdm-aligned':
        meta = q['aligned_fssdm_final']
    elif step == 0 and key == q['anchor_key']:
        meta = q['previous_selected_final']
    elif step == 600:
        meta = read(folder / 'pilots' / key / 'complete.json')
    else:
        meta = read(folder / 'checkpoints' / key / f'step-{step}.json')
    if sha(meta['checkpoint']) != meta['checkpoint_sha256']:
        raise ValueError('Checkpoint digest mismatch')
    if step and meta['updates'] != step:
        raise ValueError('Checkpoint update count mismatch')
    if key != 'fssdm-aligned' and meta.get('codes', q['candidates'][key]) != q['candidates'][key]:
        raise ValueError('Checkpoint/circuit mismatch')
    return meta


def helper(stage):
    local = module(LOCAL_SOURCE, 'frozen_local_worker')
    q = stage_protocol(stage)
    local.WORK = folder_of(stage)
    local.RADIUS_SCHEDULE = {d: {int(k): v for k, v in schedule.items()}
                            for d, schedule in q['sensitivity']['projection_radii'].items()}
    local.RADII = {d: levels[128] for d, levels in local.RADIUS_SCHEDULE.items()}
    local.guard = lambda: stage_protocol(stage)
    local.runtime = lambda final=False: runtime(stage)
    local.checkpoint_record = lambda p, key, step: checkpoint_record(stage, p, key, step)
    return local


def refit(stage):
    value = module(REFIT_SOURCE, 'frozen_refit_worker')
    value.WORK = folder_of(stage)
    value.N, value.DEV_SEED = 5000, 27341
    value.guard = lambda: runtime(stage)
    value.checkpoint_record = lambda p, key, step: checkpoint_record(stage, p, key, step)
    return value


def probe(stage, direction):
    """Measure discrete proposals on the same independent trajectory draw."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from secure_diff_nas.io import read, save, sha
    from secure_diff_nas.all_approx import checkpoint
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.model import Backbone
    q = stage_protocol(stage)
    folder = folder_of(stage)
    dest = folder / 'probes' / f'{direction}.json'
    if dest.exists():
        if read(dest)['current_checkpoint_sha256'] != q['previous_selected_final']['checkpoint_sha256']:
            raise ValueError('Stale probe result')
        return
    local = helper(stage)
    cfg = local.setup()
    bb = Backbone(cfg)
    weights = checkpoint(q['previous_selected_final']['checkpoint'])
    with np.load(cfg['teacher_cache_path']) as cache:
        states, labels = cache['states'], cache['labels']
    ids = np.random.default_rng(84200 + q['round']).choice(len(states), 32, replace=False)

    def measure(codes):
        hard = forward_model(bb, 'selected', codes)
        run = trajectory(hard, bb)
        @jax.jit
        def loss(w, target, y):
            pred = run(w, target[:, 0], y)
            truth = target[:, 1:]
            scale = jnp.maximum(jnp.mean(truth * truth, axis=(0, 2, 3, 4), keepdims=True), .01)
            return jnp.mean((pred-truth)**2/scale) + .25*jnp.mean(jnp.abs(pred[:, -1]-truth[:, -1]))
        values = [float(loss(weights, jnp.asarray(states[i:i+1]), jnp.asarray(labels[i:i+1], jnp.int32)))
                  for i in ids]
        return float(np.mean(values)) if np.isfinite(values).all() else None

    anchor_loss = measure(q['anchor_codes'])
    if anchor_loss is None:
        raise FloatingPointError('Current accepted model has nonfinite probe loss')
    proposals = []
    for n in (32, 64, 128):
        item = read(folder / 'sensitivity' / direction / f'proposal-{n}.json')
        value = measure(item['codes'])
        item.update(key=key_of(item['codes']), measured_trajectory_loss=value,
             passes_probe=value is not None and value <= 1.02 * anchor_loss)
        proposals.append(item)
        print(stage, direction, 'proposal', n, 'actual loss', value, 'anchor', anchor_loss, flush=True)
    eligible = [item for item in proposals if item['passes_probe'] and item['hamming_changes'] > 0]
    eligible.sort(key=lambda x: (x['measured_trajectory_loss'], x['hamming_changes'], x['key']))
    save(dest, dict(direction=direction, current_key=q['anchor_key'],
         current_checkpoint_sha256=q['previous_selected_final']['checkpoint_sha256'],
         ids=ids.tolist(), training_cache_sha256=sha(Path(cfg['teacher_cache_path']).with_suffix('.json')),
         anchor_loss=anchor_loss, proposals=proposals, selected=eligible[0] if eligible else None,
         scope='training-cache trajectory check; final quality decided on development metrics', completed=now()))


def jobs(stage, action, keys, step=None):
    from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS
    from secure_diff_nas.io import save
    available = queue.Queue()
    for gpu in GPUS:
        available.put(gpu)
    def one(key):
        gpu = available.get()
        try:
            cpu = (gpu-1)*16
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4',
                 OPENBLAS_NUM_THREADS='4', XLA_PYTHON_CLIENT_PREALLOCATE='false', XLA_FLAGS=COMPILER_FLAGS)
            command = ['taskset', '-c', f'{cpu}-{cpu+15}', METRICS if action == 'score' else sys.executable,
                 '-u', str(Path(__file__).resolve()), action, '--stage', stage, '--key', key]
            if step is not None:
                command += ['--step', str(step)]
            log = folder_of(stage) / 'logs' / f'{action}-{step or 0}-{key}.log'
            log.parent.mkdir(exist_ok=True)
            save(log.with_suffix('.launch.json'), dict(command=command, gpu=gpu, started=now()))
            with log.open('a') as handle:
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f'{action} {key} failed with {code}; see {log}')
            print('Completed', stage, action, key, flush=True)
        finally:
            available.put(gpu)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one, key) for key in keys]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    if errors:
        raise RuntimeError('; '.join(errors))


def make_stage(stage, number, current, scale=1.):
    from secure_diff_nas.io import read, save, sha
    global_protocol = guard()
    folder = folder_of(stage)
    prepare_folder(folder)
    q = copy.deepcopy(global_protocol['template'])
    q.update(round=number, global_protocol_sha256=sha(WORK / 'protocol.json'),
         anchor_key=current['key'], anchor_codes=current['codes'],
         previous_selected_final=current['checkpoint'], budgets=global_protocol['budgets'])
    radii = {d: {k: max(1, int(v*scale)) for k, v in levels.items()} for d, levels in SCHEDULE.items()}
    q['sensitivity'].update(seeds=[54901+100*number+i for i in range(4)],
         projection_radii=radii, radii={d: v[128] for d, v in radii.items()},
         trainable_weights=False, gradient='recomputed at this rounds accepted circuit AND weights')
    q['adaptation'].update(seed=735193+100*number, source=current['checkpoint']['checkpoint_sha256'])
    path = folder / 'protocol.json'
    if path.exists() and read(path) != json.loads(json.dumps(q)):
        raise ValueError('Round starting point changed after freeze')
    save(path, q)
    return q


def dominates(metric, incumbent):
    # Conservative development acceptance, not a claim of statistical significance.
    return (metric['fid_std'] <= incumbent['fid_std'] and metric['kid'] <= incumbent['kid']
            and metric['class_acc'] >= incumbent['class_acc']
            and (metric['fid_std'] < incumbent['fid_std'] or metric['kid'] < incumbent['kid']
                 or metric['class_acc'] > incumbent['class_acc']))


def formal_train(stage, key, step):
    """Reuse only an already completed, exactly matched historical 20k circuit."""
    from secure_diff_nas.io import read, save
    p = guard()
    q = runtime(stage)
    old = next((item for item in p['historical_starts'] if item['key'] == key), None)
    if old is not None and step == 20000 and old['codes'] == q['candidates'][key]:
        meta = dict(old['checkpoint'], reused_exact_matched_checkpoint=True,
                    reused_from=old['meta_path'])
        dest = folder_of(stage) / 'checkpoints' / key
        save(dest / 'step-20000.json', meta)
        save(dest / 'status.json', dict(step=20000, target=20000,
             phase='reused verified matched 20000-update checkpoint', updated=now()))
        print('Reused verified matched historical 20k weights', key, flush=True)
        return
    refit(stage).train(key, step)


def run(check=False):
    import numpy as np
    from secure_diff_nas.io import read, save, sha, table
    p = guard()
    assert not dominates(dict(fid_std=2., kid=.01, class_acc=.9), dict(fid_std=1., kid=.01, class_acc=.9))
    assert dominates(dict(fid_std=.9, kid=.01, class_acc=.9), dict(fid_std=1., kid=.01, class_acc=.9))
    assert not dominates(dict(fid_std=.9, kid=.01, class_acc=.8), dict(fid_std=1., kid=.01, class_acc=.9))
    if check:
        print('Source and budget guards, acceptance nonregression, initial weights/policy validated', flush=True)
        return
    with (WORK / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='running', phase='initializing iterative search', started=now(),
                     completed=[], round=0, max_rounds=MAX_ROUNDS, automatic_retraining=True)
        def phase(label, **fields):
            state.update(phase=label, updated=now(), **fields)
            save(WORK / 'status.json', state)
        current = p['initial']
        pool = {current['key']: current}
        scale = 1.
        try:
            make_stage('references', 0, current)
            phase('matched development references')
            for action in ('sample', 'score'):
                jobs('references', action, [current['key']], 0)
            current = dict(current, metric=read(WORK/'references/development/0'/current['key']/'images.metrics.json'))
            pool[current['key']] = current
            for number in range(1, MAX_ROUNDS+1):
                stage = f'round-{number:02d}'
                q = make_stage(stage, number, current, scale)
                folder = folder_of(stage)
                decision_path = folder/'decision.json'
                if decision_path.exists():
                    decision = read(decision_path)
                    current, scale = decision['accepted'], decision['next_radius_scale']
                    for item in decision['evaluated']:
                        pool[item['key']] = item
                    continue
                phase('current architecture and weight gradient recomputation', round=number,
                      current_key=current['key'], current_checkpoint_sha256=current['checkpoint']['checkpoint_sha256'])
                jobs(stage, 'sensitivity', list(DIRECTIONS))
                for direction in DIRECTIONS:
                    proof = read(folder/'sensitivity'/direction/'complete.json')
                    if proof['anchor_checkpoint_sha256'] != current['checkpoint']['checkpoint_sha256']:
                        raise ValueError('Gradient was computed using stale weights')
                phase('discrete trajectory checks before adaptation', round=number)
                jobs(stage, 'probe', list(DIRECTIONS))
                candidates, origins = {}, {}
                for direction in DIRECTIONS:
                    item = read(folder/'probes'/f'{direction}.json')['selected']
                    if item:
                        candidates[item['key']] = item['codes']
                        origins.setdefault(item['key'], []).append(item)
                candidates[current['key']] = current['codes']
                save(folder/'local-roster.json', dict(candidates=candidates, origins=origins,
                     incumbent_control=current['key'], source_protocol_sha256=sha(folder/'protocol.json')))
                phase('600-update paired adaptation including incumbent control', round=number,
                      candidates=list(candidates))
                jobs(stage, 'adapt', list(candidates))
                for action in ('sample', 'score'):
                    phase('5000-image round development '+action, round=number)
                    jobs(stage, action, list(candidates), 600)
                evaluated = []
                for key, codes in candidates.items():
                    metric = read(folder/'development/600'/key/'images.metrics.json')
                    if metric['n'] != 5000 or metric['seed'] != 27341:
                        raise ValueError('Round evaluation protocol differs')
                    meta = read(folder/'pilots'/key/'complete.json')
                    if meta['source_sha256'] != current['checkpoint']['checkpoint_sha256']:
                        raise ValueError('Adaptation started from stale weights')
                    for name in ['classifier_sha256', 'kid_reference_sha256', 'metric', 'image_quantization']:
                        if metric[name] != current['metric'][name]:
                            raise ValueError('Round metric definition differs: '+name)
                    evaluated.append(dict(key=key, codes=codes, metric=metric, checkpoint=meta,
                         source_round=number, dominates_incumbent=dominates(metric, current['metric'])))
                eligible = [item for item in evaluated if item['dominates_incumbent']]
                eligible.sort(key=lambda x: (x['metric']['fid_std'], x['metric']['kid'], -x['metric']['class_acc']))
                accepted = eligible[0] if eligible else current
                next_scale = 1. if eligible else max(.25, scale*.5)
                decision = dict(previous=current, accepted=accepted, evaluated=evaluated,
                     changed_architecture=accepted['key'] != current['key'],
                     changed_weights=accepted['checkpoint']['checkpoint_sha256'] != current['checkpoint']['checkpoint_sha256'],
                     next_radius_scale=next_scale, budgets=p['budgets'], completed=now())
                save(decision_path, decision)
                for item in evaluated:
                    if item['key'] not in pool or item['metric']['fid_std'] < pool[item['key']]['metric']['fid_std']:
                        pool[item['key']] = item
                current, scale = accepted, next_scale
                state['completed'].append(stage)
                phase('round acceptance complete', round=number, accepted_key=current['key'],
                      changed_architecture=decision['changed_architecture'], changed_weights=decision['changed_weights'])
            # Retain the historical incumbent, and rank all development-screened architectures.
            ranked = sorted(pool.values(), key=lambda x: (x['metric']['fid_std'], x['metric']['kid'], -x['metric']['class_acc']))
            chosen = [p['initial']['key']]
            for item in ranked:
                if item['key'] not in chosen:
                    chosen.append(item['key'])
                if len(chosen) == 4:
                    break
            final_codes = {key: pool[key]['codes'] for key in chosen}
            fq = make_stage('final', MAX_ROUNDS+1, current)
            save(WORK/'final/local-roster.json', dict(candidates=final_codes))
            save(WORK/'final-selection.json', dict(keys=chosen, candidates=final_codes,
                 incumbent_retained=p['initial']['key'], accepted_current=current,
                 rule='retain historical incumbent; fill by development FID, KID, accuracy',
                 screening_depth_varies=True, formal_training_matched=True, completed=now()))
            phase('matched 20000-update formal retraining', finalists=chosen)
            jobs('final', 'train', chosen, 20000)
            for action in ('sample', 'score'):
                phase('20000-update development '+action)
                jobs('final', action, chosen+['fssdm-aligned'], 20000)
            rows = []
            for key in chosen+['fssdm-aligned']:
                metric = read(WORK/'final/development/20000'/key/'images.metrics.json')
                rows.append(dict(key=key, fid=metric['fid_std'], kid=metric['kid'],
                     class_accuracy=metric['class_acc'], n=metric['n'], seed=metric['seed']))
            table(WORK/'comparison-20000.csv', rows)
            save(WORK/'result.json', dict(rows=rows, accepted=current, budgets=p['budgets'],
                 cost_scope=p['cost_scope'], secure_validation='pending', completed=now()))
            phase('iterative search and matched development evaluation complete', status='complete')
        except Exception as error:
            phase('iterative search failed', status='failed', error=str(error))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'run', 'check', 'sensitivity', 'probe', 'adapt', 'train', 'sample', 'score'])
    parser.add_argument('--stage')
    parser.add_argument('--key')
    parser.add_argument('--step', type=int)
    args = parser.parse_args()
    setup()
    if args.action == 'register':
        register()
    elif args.action in ('run', 'check'):
        run(args.action == 'check')
    elif args.action == 'sensitivity':
        helper(args.stage).sensitivity(args.key)
    elif args.action == 'probe':
        probe(args.stage, args.key)
    elif args.action == 'adapt':
        helper(args.stage).adapt(args.key)
    elif args.action == 'train':
        formal_train(args.stage, args.key, args.step)
    else:
        getattr(refit(args.stage), args.action)(args.key, args.step)
