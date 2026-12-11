"""Versioned development-only re-ranking of the four frozen full NAS circuits."""
from pathlib import Path
import argparse
import concurrent.futures
import datetime
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'secure_diff_nas').is_dir())
BASE = ROOT / 'results/cifar10_joint_fss_v1'
WORK = ROOT / 'results/cifar10_four_candidate_refit_v1'
CONFIG = BASE / 'deployment-runtime.yaml'
METRICS = 'python'
GPUS = (1, 2, 3, 4)
SEED = 3342
DEV_SEED = 17341
N = 5000


def now():
    return datetime.datetime.now().astimezone().isoformat()


def setup():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ['FDM_CONFIG'] = str(CONFIG)
    from secure_diff_nas.cli import config
    return config(CONFIG)


def guard():
    setup()
    from secure_diff_nas.io import read, sha
    p = read(WORK / 'protocol.json')
    changed = [name for name, digest in p['artifacts'].items() if sha(name) != digest]
    if changed:
        raise ValueError('Frozen refit input changed: ' + repr(changed))
    return p


def register():
    cfg = setup()
    from secure_diff_nas.io import read, save, sha
    from secure_diff_nas.joint_fss_space import Space, START
    import numpy as np
    manifest = read(ROOT / 'implement-stage/cifar10-code-manifest.json')
    changed = [name for name, digest in manifest.items() if sha(ROOT / name) != digest]
    if changed:
        raise ValueError('Original source manifest changed: ' + repr(changed))
    roster = read(BASE / 'roster.json')
    keys = roster['groups']['full']
    selected = read(BASE / 'selection.json')['key']
    if len(keys) != 4 or len(set(keys)) != 4:
        raise ValueError('Expected exactly four unique full NAS circuits')
    candidates = {key: roster['architectures'][key] for key in keys}
    space = Space()
    for codes in candidates.values():
        space.validate([np.asarray(c, np.int32) for c in codes])
    prior = read(BASE / 'continuation-20000/selected-3342/complete.json')
    aligned_root = ROOT / 'results/fssdm_aligned_v1/cifar10'
    aligned = read(aligned_root / 'official-3342/complete.json')
    for label, meta in [('previous PrivDM', prior), ('aligned FSSDM', aligned)]:
        if meta['updates'] != 20000 or sha(meta['checkpoint']) != meta['checkpoint_sha256']:
            raise ValueError('Invalid existing final model: ' + label)
        if meta.get('source_sha256') != sha(START):
            raise ValueError('Different common initialization: ' + label)
    if prior['codes'] != candidates[selected]:
        raise ValueError('Previously selected circuit differs')
    files = [Path(__file__).resolve(), CONFIG, BASE / 'roster.json', BASE / 'selection.json',
             BASE / 'budget.json', BASE / 'route-check.json', START, BASE / 'classifier.pt',
             Path(cfg['split_indices']), Path(cfg['teacher_cache_path']).with_suffix('.json'),
             BASE / 'continuation-20000/selected-3342/complete.json', Path(prior['checkpoint']),
             aligned_root / 'official-3342/complete.json', Path(aligned['checkpoint']),
             aligned_root / 'protocol.json', aligned_root / 'config.yaml',
             BASE / 'selected-3342/config.json', BASE / 'selected-3342/transition.json',
             BASE / 'selected-3342/transition.npz',
             BASE / 'metric-reference/reference.json',
             BASE / 'metric-reference/cifar10-train-clean-features.npy']
    artifacts = {str((ROOT / name).resolve()): digest for name, digest in manifest.items()}
    for f in files:
        artifacts[str(f.resolve())] = sha(f)
    for f in (ROOT / 'implement-stage/fssdm_aligned').rglob('*.py'):
        artifacts[str(f.resolve())] = sha(f)
    p = dict(version='cifar10-four-full-refit-v1', candidates=candidates, previous_selected=selected,
             training_seed=SEED, source_checkpoint=str(START), source_sha256=sha(START),
             phases=[['transition', 6000], ['image', 7500], ['terminal', 6500]],
             screening_step=10000, finalists=2, final_step=20000,
             previous_selected_final=prior, aligned_fssdm_final=aligned,
             development=dict(n=N, seed=DEV_SEED, generation_ids='400000000..400004999',
                              labels='index modulo ten; 500 images per class',
                              reference='Clean-FID/KID cifar10/train/clean',
                              selection='lowest development FID; KID then circuit key break ties'),
             future_final_sampling_seed=18341, future_final_evaluation_launched=False,
             resource_budgets=read(BASE / 'budget.json')['budgets'],
             resource_scope='prior 600-update feasibility is provisional; no new ciphertext claim',
             official_test_used=False, historical_test_results='already exposed; exploratory follow-up',
             q24_bulk_evaluation=False, full_secure_validation_launched=False, artifacts=artifacts)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'protocol.json'
    if path.exists() and read(path) != p:
        raise ValueError('Refit protocol changed after registration')
    save(path, p)
    link = WORK / 'classifier.pt'
    if not link.exists():
        link.symlink_to((BASE / 'classifier.pt').resolve())
    print('Registered four candidates:', keys, flush=True)


def checkpoint_record(p, key, step):
    from secure_diff_nas.io import read, sha
    if key == 'fssdm-aligned':
        if step != 20000:
            raise ValueError('Aligned reference only has final evaluation here')
        meta = p['aligned_fssdm_final']
    elif key == p['previous_selected'] and step == 20000:
        meta = p['previous_selected_final']
    else:
        meta = read(WORK / 'checkpoints' / key / f'step-{step}.json')
    if sha(meta['checkpoint']) != meta['checkpoint_sha256'] or meta['updates'] != step:
        raise ValueError('Changed checkpoint')
    return meta


def train(key, target):
    p = guard()
    if key not in p['candidates'] or target not in (10000, 20000):
        raise ValueError('Unregistered training request')
    import jax
    import numpy as np
    from flax import serialization
    from secure_diff_nas.all_approx import checkpoint, save_checkpoint
    from secure_diff_nas.fair_ddpm_train import atomic_state, write_status
    from secure_diff_nas.joint_fss_train import prepare_stage, Batches
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.model import Backbone
    from secure_diff_nas.io import read, save, sha
    cfg = setup()
    folder = WORK / 'checkpoints' / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f'step-{target}.json').exists():
        checkpoint_record(p, key, target)
        return
    bb = Backbone(cfg)
    predict = forward_model(bb, 'selected', p['candidates'][key])
    data = Batches(cfg, bb, SEED)
    source = Path(p['source_checkpoint'])
    offset = 0
    past = read(folder / 'status.json').get('active_seconds', 0.) if (folder / 'status.json').exists() else 0.
    started = time.monotonic()
    for phase, count in p['phases']:
        mark = folder / (phase + '.json')
        final = folder / (phase + '.npz')
        if mark.exists():
            if read(mark)['checkpoint_sha256'] != sha(final):
                raise ValueError('Changed phase checkpoint')
            source = final
            offset += count
            continue
        # The existing winner already completed this exact first phase from S0.
        if phase == 'transition' and key == p['previous_selected']:
            old = BASE / 'selected-3342'
            c = read(old / 'config.json')
            if c['seed'] != SEED or c['codes'] != p['candidates'][key] or c['source_sha256'] != p['source_sha256']:
                raise ValueError('Cannot reuse unmatched transition phase')
            if not final.exists():
                final.symlink_to((old / 'transition.npz').resolve())
            if final.resolve() != (old / 'transition.npz').resolve():
                raise ValueError('Changed reused transition path')
            save(mark, dict(phase=phase, updates=count, checkpoint_sha256=sha(final),
                            source_sha256=sha(source), reused_from=str(old / 'transition.json')))
            source = final
            offset += count
            continue
        limit = min(count, target - offset)
        write_status(folder, offset, target, past + time.monotonic() - started,
                     phase=phase + ' compile/resume', candidate=key)
        state, update = prepare_stage(phase, predict, bb, checkpoint(source), SEED)
        state_path = folder / (phase + '.msgpack')
        step = 0
        if state_path.exists():
            state, step = serialization.from_bytes((state, 0), state_path.read_bytes())
        for i in range(int(step), limit):
            state, loss = update(state, *data.batch(phase, i))
            value = np.asarray(loss)
            if not np.isfinite(value).all():
                raise FloatingPointError((key, phase, i, value))
            if i == step or (i + 1) % 100 == 0 or i + 1 == limit:
                write_status(folder, offset + i + 1, target, past + time.monotonic() - started,
                             phase=phase, loss=value.tolist(), candidate=key)
                print(key, phase, i + 1, value.tolist(), now(), flush=True)
            if (i + 1) % 200 == 0 or i + 1 == limit:
                atomic_state(state_path, (state, i + 1))
        weights = state[1] if phase == 'image' else state[2] if phase == 'terminal' else state[0]
        if limit == count:
            save_checkpoint(final, weights)
            save(mark, dict(phase=phase, updates=count, checkpoint_sha256=sha(final), source_sha256=sha(source)))
        if offset + limit == target:
            dest = folder / f'step-{target}.npz'
            save_checkpoint(dest, weights)
            save(folder / f'step-{target}.json', dict(checkpoint=str(dest), checkpoint_sha256=sha(dest),
                 updates=target, seed=SEED, codes=p['candidates'][key], source_sha256=p['source_sha256'],
                 protocol_sha256=sha(WORK / 'protocol.json'), completed=now()))
            write_status(folder, target, target, past + time.monotonic() - started,
                         phase='screening ready' if target == 10000 else 'complete', candidate=key)
            return
        source = final
        offset += count
        del state, update
        jax.clear_caches()


def sample(key, step):
    p = guard()
    cfg = setup()
    if key == 'fssdm-aligned':
        sys.path.insert(0, str(ROOT / 'implement-stage/fssdm_aligned'))
        import runner
        cfg = runner.setup('cifar10')
    import jax
    import jax.numpy as jnp
    import numpy as np
    from secure_diff_nas.all_approx import checkpoint, write_npz, GRID, PREV
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.model import Backbone, noise
    from secure_diff_nas.io import read, save, sha
    meta = checkpoint_record(p, key, step)
    folder = WORK / 'development' / str(step) / key
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / 'images.npz'
    receipt = folder / 'generated.json'
    if receipt.exists():
        q = read(receipt)
        if q['images_sha256'] != sha(dest) or q['checkpoint_sha256'] != meta['checkpoint_sha256']:
            raise ValueError('Changed development archive')
        return
    bb = Backbone(cfg)
    model = forward_model(bb, 'official' if key == 'fssdm-aligned' else 'selected',
                          None if key == 'fssdm-aligned' else p['candidates'][key])
    generate = jax.jit(lambda w, z, y: trajectory(model, bb)(w, z, y)[:, -1])
    weights = checkpoint(meta['checkpoint'])
    ids = np.arange(N, dtype=np.uint32) + 400_000_000
    labels = np.arange(N, dtype=np.int32) % 10
    chunks = folder / 'chunks'
    chunks.mkdir(exist_ok=True)
    values = []
    for start in range(0, N, 500):
        file = chunks / f'{start:05d}.npy'
        if file.exists():
            part = np.load(file)
        else:
            batches = []
            for off in range(start, min(N, start + 500), 8):
                end = min(start + 500, off + 8, N)
                yy = labels[off:end]
                xx = np.asarray(generate(weights, noise(DEV_SEED, ids[off:end], bb.image_shape), jnp.asarray(yy)))
                if not np.isfinite(xx).all():
                    raise FloatingPointError('Nonfinite development image')
                batches.append(np.clip((xx + 1.) * .5, 0., 1.))
            part = np.concatenate(batches)
            temp = file.with_suffix('.tmp')
            with temp.open('wb') as handle:
                np.save(handle, part)
            os.replace(temp, file)
        if part.shape != (min(500, N - start), 32, 32, 3) or not np.isfinite(part).all():
            raise ValueError('Invalid resumed development chunk')
        values.append(part)
        print(key, step, 'development images', start + len(part), '/', N, flush=True)
    write_npz(dest, images=np.concatenate(values), labels=labels, generation_ids=ids,
              reference_indices=np.empty(0, np.int32), seed=DEV_SEED, timesteps=GRID,
              previous_timesteps=PREV, checkpoint_sha256=meta['checkpoint_sha256'])
    save(receipt, dict(checkpoint_sha256=meta['checkpoint_sha256'], images_sha256=sha(dest),
                       protocol_sha256=sha(WORK / 'protocol.json'), n=N, seed=DEV_SEED,
                       official_test_used=False, completed=now()))


def score(key, step):
    p = guard()
    cfg = setup()
    from secure_diff_nas.io import read, sha
    from secure_diff_nas.cifar10_metrics import score_archive
    meta = checkpoint_record(p, key, step)
    source = WORK / 'development' / str(step) / key / 'images.npz'
    proof = read(source.parent / 'generated.json')
    if proof['images_sha256'] != sha(source) or proof['checkpoint_sha256'] != meta['checkpoint_sha256']:
        raise ValueError('Development evaluation provenance differs')
    marker = source.with_suffix('.metrics.json')
    if marker.exists():
        q = read(marker)
        if q['images_sha256'] != sha(source) or q['n'] != N or q['seed'] != DEV_SEED:
            raise ValueError('Changed development metrics')
        return
    score_archive(dict(cfg, run_dir=str(WORK), selection_holdout=N), source, 'development')


def jobs(action, keys, step):
    from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS
    from secure_diff_nas.io import save
    def one(item):
        rank, key = item
        gpu = GPUS[rank % len(GPUS)]
        cpu_start = (gpu - 1) * 16
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', XLA_FLAGS=COMPILER_FLAGS)
        python = METRICS if action == 'score' else sys.executable
        command = ['taskset', '-c', f'{cpu_start}-{cpu_start + 15}', python, '-u',
                   str(Path(__file__).resolve()), action, '--key', key, '--step', str(step)]
        log = WORK / 'logs' / f'{action}-{step}-{key}.log'
        log.parent.mkdir(exist_ok=True)
        save(log.with_suffix('.launch.json'), dict(command=command, gpu=gpu, started=now()))
        with log.open('a') as handle:
            code = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code:
            raise RuntimeError(f'{action} {key} exited {code}; inspect {log}')
        return key
    failures = []
    # No retry loop: preserve each failure and let other independent jobs finish.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(one, item) for item in enumerate(keys)]
        for future in concurrent.futures.as_completed(futures):
            try:
                print('Completed', action, step, future.result(), flush=True)
            except Exception as error:
                failures.append(str(error))
    if failures:
        raise RuntimeError('; '.join(failures))


def ranking(keys, step):
    from secure_diff_nas.io import read, table
    rows = []
    for key in keys:
        q = read(WORK / 'development' / str(step) / key / 'images.metrics.json')
        rows.append(dict(key=key, updates=step, fid=q['fid_std'], kid=q['kid'],
                         class_accuracy=q['class_acc'], n=q['n'], seed=q['seed']))
    rows.sort(key=lambda row: (row['fid'], row['kid'], row['key']))
    table(WORK / f'development-{step}.csv', rows)
    return rows


def run():
    p = guard()
    from secure_diff_nas.io import save
    with (WORK / 'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='running', started=now(), completed=[], official_test_used=False)
        try:
            keys = list(p['candidates'])
            for action in ('train', 'sample', 'score'):
                state.update(phase=action + '-10000', updated=now())
                save(WORK / 'status.json', state)
                jobs(action, keys, 10000)
                state['completed'].append(action + '-10000')
            rows = ranking(keys, 10000)
            finalists = [row['key'] for row in rows[:2]]
            save(WORK / 'screening-selection.json', dict(keys=finalists, rows=rows,
                 rule=p['development']['selection'], official_test_used=False,
                 scope='development ranking only; no final resource feasibility claim'))
            state.update(phase='train-20000', finalists=finalists, updated=now())
            save(WORK / 'status.json', state)
            jobs('train', [key for key in finalists if key != p['previous_selected']], 20000)
            state['completed'].append('train-20000')
            compared = list(dict.fromkeys(finalists + [p['previous_selected'], 'fssdm-aligned']))
            for action in ('sample', 'score'):
                state.update(phase=action + '-20000', updated=now())
                save(WORK / 'status.json', state)
                jobs(action, compared, 20000)
                state['completed'].append(action + '-20000')
            rows = ranking(compared, 20000)
            eligible = [row for row in rows if row['key'] in finalists + [p['previous_selected']]]
            save(WORK / 'result.json', dict(best_development=eligible[0], rows=rows,
                 finalists=finalists, official_test_used=False, secure_feasibility='pending final-weight validation',
                 future_final_sampling_seed=p['future_final_sampling_seed'], completed=now()))
            state.update(status='complete', phase='development comparison complete', updated=now())
            save(WORK / 'status.json', state)
        except Exception as error:
            state.update(status='failed', error=str(error), updated=now())
            save(WORK / 'status.json', state)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'run', 'train', 'sample', 'score'])
    parser.add_argument('--key')
    parser.add_argument('--step', type=int)
    args = parser.parse_args()
    if args.action in ('register', 'run'):
        globals()[args.action]()
    else:
        globals()[args.action](args.key, args.step)
