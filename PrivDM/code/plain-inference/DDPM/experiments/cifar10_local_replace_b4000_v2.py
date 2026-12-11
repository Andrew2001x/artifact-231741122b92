"""Fresh CIFAR10 local replacement search under the user revised 4000s budgets."""
from pathlib import Path
import argparse
import concurrent.futures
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
WORK = ROOT / 'results/cifar10_local_replace_b4000_v2_20261206'
CONFIG = BASE / 'deployment-runtime.yaml'
GPUS = (1, 2, 3, 4)
METRICS = 'python'
FIELDS = ('online_s', 'comm_B', 'endpoint_calls', 'offline_s', 'key_B')
BUDGETS = (4000., 25_000_000_000., 45_000_000., 4500., 1_100_000_000_000.)
DIRECTIONS = ('activation', 'norm', 'attention', 'joint')
GROUP_IDS = {'activation': (0,), 'norm': (2,), 'attention': (1,), 'joint': (0, 1, 2)}
RADII = {'activation': 64, 'norm': 48, 'attention': 12, 'joint': 96}
DEV_SEED, FINAL_SEED, N_DEV = 27341, 29341, 5000


def now():
    return datetime.datetime.now().astimezone().isoformat()


def setup():
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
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
        raise ValueError('Frozen local-search source/input changed: ' + repr(changed))
    return p


def costs(p):
    import numpy as np
    from secure_diff_nas.io import read
    from secure_diff_nas.joint_fss_space import Space, Prices
    space = Space()
    raw = read(BASE / 'cost-anchor-fssdm.json')['metrics']
    price = Prices(space, read(BASE / 'new-prices.json'), [raw[k] for k in FIELDS])
    price.anchor += np.asarray(p['cost_model']['anchor_residual'])
    price.budgets = np.asarray(BUDGETS)
    return space, price


def register():
    cfg = setup()
    import numpy as np
    from secure_diff_nas.io import read, save, sha
    from secure_diff_nas.joint_fss_space import Space, Prices
    manifest_path = ROOT / 'implement-stage/cifar10-code-manifest.json'
    manifest = read(manifest_path)
    changed = [name for name, digest in manifest.items() if sha(ROOT / name) != digest]
    if changed:
        raise ValueError('Original frozen code changed: ' + repr(changed))
    selection = read(BASE / 'selection.json')
    key, anchor = selection['key'], selection['codes']
    measured = next(row for row in selection['candidates'] if row['key'] == key)
    space = Space()
    raw = read(BASE / 'cost-anchor-fssdm.json')['metrics']
    price = Prices(space, read(BASE / 'new-prices.json'), [raw[k] for k in FIELDS])
    estimate = price.discrete([np.asarray(c) for c in anchor])
    residual = np.asarray([measured[k] for k in FIELDS]) - estimate
    ref = read(BASE / 'continuation-20000/selected-3342/complete.json')
    fss = ROOT / 'results/fssdm_aligned_v1/cifar10'
    baseline = read(fss / 'official-3342/complete.json')
    source = Path(cfg['common_start_checkpoint'])
    for q in (ref, baseline):
        if q['updates'] != 20000 or q['seed'] != 3342 or q['source_sha256'] != sha(source):
            raise ValueError('Reference final training recipe differs')
        if sha(q['checkpoint']) != q['checkpoint_sha256']:
            raise ValueError('Reference weights changed')
    files = [Path(__file__).resolve(), ROOT / 'implement-stage/cifar10_four_candidate_refit.py',
             manifest_path, CONFIG, BASE / 'selection.json', BASE / 'new-prices.json',
             BASE / 'cost-anchor-fssdm.json', BASE / 'fair/cost-targets.json',
             BASE / 'continuation-20000/selected-3342/complete.json', Path(ref['checkpoint']),
             fss / 'official-3342/complete.json', Path(baseline['checkpoint']),
             fss / 'protocol.json', fss / 'config.yaml', source, BASE / 'classifier.pt',
             Path(cfg['operator_coefficients']), Path(cfg['split_indices']),
             Path(cfg['teacher_cache_path']).with_suffix('.json'),
             BASE / 'metric-reference/reference.json',
             BASE / 'metric-reference/cifar10-train-clean-features.npy']
    files += list((ROOT / 'implement-stage/fssdm_aligned').rglob('*.py'))
    artifacts = {str((ROOT / name).resolve()): digest for name, digest in manifest.items()}
    artifacts.update({str(f.resolve()): sha(f) for f in files})
    p = dict(version='trajectory-gradient-local-replacement-b4000-v2', anchor_key=key, anchor_codes=anchor,
             previous_selected=key, previous_selected_final=ref, aligned_fssdm_final=baseline,
             source_checkpoint=str(source), source_sha256=sha(source), training_seed=3342,
             phases=[['transition', 6000], ['image', 7500], ['terminal', 6500]],
             budgets=dict(zip(FIELDS, BUDGETS)), internal_budget_fraction=.97,
             quality_targets=dict(accuracy_absolute_gain=.01, fid_fraction=.95, kid_fraction=.95),
             sensitivity=dict(directions=list(DIRECTIONS), seeds=[53901, 53902, 53903, 53904],
                              batches=128, trajectories_per_batch=2, microbatch=1,
                              projection_batches=[32, 64, 128], radii=RADII,
                              loss='normalized five-step trajectory MSE + 0.25 final image L1',
                              trainable_weights=False, gradient='candidate probability sensitivities at one-hot anchor'),
             adaptation=dict(updates=600, seed=735193, source=ref['checkpoint_sha256']),
             formal_retrain=dict(candidates=4, updates=20000, seed=3342, initialization='common S0'),
             development=dict(n=N_DEV, seed=DEV_SEED, reference='Clean-FID/KID cifar10/train/clean'),
             final=dict(n=50000, seed=FINAL_SEED, paired_baseline=True,
                        architecture_selection_after_access=False),
             generation_ids='400000000 + sample index; balanced labels index modulo ten',
             cost_model=dict(raw_anchor=estimate.tolist(), measured_anchor=[measured[k] for k in FIELDS],
                             anchor_residual=residual.tolist(), measured_checkpoint_stage='600-update selected pilot',
                             status='historical-backend shape-specific estimates; corrected-backend final secure feasibility unverified'),
             secure_validation='pending separate actual request and storage transport repair',
             q24_bulk_evaluation=False, previous_results_exposed=True, artifacts=artifacts)
    if not np.all(np.asarray(p['cost_model']['measured_anchor']) <= .97 * np.asarray(BUDGETS)):
        raise ValueError('Existing anchor does not fit internal new budgets')
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'protocol.json'
    if path.exists() and read(path) != p:
        raise ValueError('Local-search protocol changed after registration')
    save(path, p)
    print('Registered new local-search budgets', p['budgets'], flush=True)


def project(space, price, anchor, utility, groups, radius):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import block_diag, csr_matrix, vstack
    from secure_diff_nas.joint_fss_space import CHOICES
    masks = []
    changed = []
    for g, (valid, code) in enumerate(zip(space.valid, anchor)):
        legal = valid.copy()
        hot = np.eye(legal.shape[-1], dtype=bool)[code]
        if g not in groups:
            legal &= hot
        masks.append(legal.ravel())
        changed.append((~hot).ravel().astype(float))
    masks = np.concatenate(masks)
    change = np.concatenate(changed)
    score = np.concatenate([u.ravel() for u in utility])
    score = score / max(float(np.max(np.abs(score[masks]))), 1e-12)
    score -= 1e-7 * change
    one = block_diag([np.kron(np.eye(c.size), np.ones(len(opts))) for c, opts in zip(anchor, CHOICES)], format='csr')
    prices = np.concatenate([np.broadcast_to(d, (5, *d.shape)).reshape(-1, 5) for d in price.delta]).T
    limits = .97 * np.asarray(BUDGETS)
    a = vstack([one, csr_matrix(prices / limits[:, None]), csr_matrix(change[None, :])])
    lower = np.r_[np.ones(one.shape[0]), np.full(5, -np.inf), -np.inf]
    upper = np.r_[np.ones(one.shape[0]), (limits - price.anchor) / limits, radius]
    result = milp(-score, integrality=np.ones(len(score)), bounds=Bounds(0, masks.astype(float)),
                  constraints=LinearConstraint(a, lower, upper),
                  options=dict(time_limit=180., mip_rel_gap=1e-5))
    if result.x is None:
        raise RuntimeError('No feasible local projection: ' + result.message)
    codes = []
    at = 0
    for c, opts in zip(anchor, CHOICES):
        n = c.size * len(opts)
        codes.append(result.x[at:at+n].reshape(*c.shape, len(opts)).argmax(-1).astype(np.int32))
        at += n
    space.validate(codes)
    distance = sum(int(np.sum(x != y)) for x, y in zip(codes, anchor))
    estimate = price.discrete(codes)
    if distance > radius or np.any(estimate > limits + 1e-3):
        raise ValueError('Discrete projected circuit violates registered constraints')
    return codes, estimate, distance


def sensitivity(direction):
    p = guard()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from secure_diff_nas.io import read, save, sha
    from secure_diff_nas.all_approx import checkpoint, write_npz
    from secure_diff_nas.joint_fss_routes import JointRoutes, forward_model
    from secure_diff_nas.joint_fss_space import CHOICES
    from secure_diff_nas.fair_ddpm_routes import time_rows
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.model import Backbone
    folder = WORK / 'sensitivity' / direction
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        return
    space, price = costs(p)
    anchor = [np.asarray(c, np.int32) for c in p['anchor_codes']]
    groups = GROUP_IDS[direction]
    class LocalRoutes(JointRoutes):
        def mix(self, module, label, g, apply):
            if g in groups:
                return super().mix(module, label, g, apply)
            site = (module.scope.path_text.rstrip('/') + '/' + label).lstrip('/')
            slot = self.space.slots[g][site]
            allowed = np.unique(anchor[g][:, slot])
            if len(allowed) == 1:
                return apply(CHOICES[g][allowed[0]])
            current = jnp.asarray(anchor[g])[self.rows, slot]
            out = None
            for k in allowed:
                value = apply(CHOICES[g][k])
                part = (current == k).reshape((len(current),) + (1,) * (value.ndim - 1)) * value
                out = part if out is None else out + part
            return out
    cfg = setup()
    bb = Backbone(cfg)
    routes = LocalRoutes(space, None)
    model = bb.model(routes)
    def predict(w, x, t, y, probs):
        routes.active = tuple(a[time_rows(t)] for a in probs)
        routes.rows = time_rows(t)
        try:
            return model.apply({'params': w}, x, t, y)
        finally:
            routes.active = None
    weights = checkpoint(p['previous_selected_final']['checkpoint'])
    hot = tuple(jnp.asarray(np.eye(len(opts), dtype=np.float32)[code]) for opts, code in zip(CHOICES, anchor))
    def objective(probs, w, states, labels):
        pred = trajectory(lambda w, x, t, y: predict(w, x, t, y, probs), bb)(w, states[:, 0], labels)
        target = states[:, 1:]
        scale = jnp.maximum(jnp.mean(target * target, axis=(0, 2, 3, 4), keepdims=True), .01)
        return jnp.mean(jnp.square(pred - target) / scale) + .25 * jnp.mean(jnp.abs(pred[:, -1] - target[:, -1]))
    evaluate = jax.jit(jax.value_and_grad(objective, 0))
    hard_predict = forward_model(bb, 'selected', anchor)
    def hard_objective(w, states, labels):
        pred = trajectory(hard_predict, bb)(w, states[:, 0], labels)
        target = states[:, 1:]
        scale = jnp.maximum(jnp.mean(target * target, axis=(0, 2, 3, 4), keepdims=True), .01)
        return jnp.mean(jnp.square(pred-target)/scale) + .25*jnp.mean(jnp.abs(pred[:, -1]-target[:, -1]))
    hard_evaluate = jax.jit(hard_objective)
    with np.load(cfg['teacher_cache_path']) as cache:
        states, labels = cache['states'], cache['labels']
    cumulative = [np.zeros_like(np.asarray(h), dtype=np.float64) for h in hot]
    start, loss_sum = 0, 0.
    resume = folder / 'resume.npz'
    if resume.exists():
        with np.load(resume) as pack:
            start, loss_sum = int(pack['batches']), float(pack['loss_sum'])
            cumulative = [pack[f'gradient-{g}'] for g in range(3)]
    seed = p['sensitivity']['seeds'][DIRECTIONS.index(direction)]
    begin = time.monotonic()
    save(folder / 'status.json', dict(phase='compile/trajectory gradient', batches=start, target=128, updated=now()))
    for i in range(start, 128):
        ids = np.random.default_rng(np.random.SeedSequence([seed, i])).choice(len(states), 2, replace=False)
        for ix in ids:
            value, gradient = evaluate(hot, weights, jnp.asarray(states[ix:ix+1]), jnp.asarray(labels[ix:ix+1], jnp.int32))
            value = float(value)
            arrays = [np.asarray(g) for g in gradient]
            if not np.isfinite(value) or not all(np.isfinite(g).all() for g in arrays):
                raise FloatingPointError((direction, i, value))
            if i == 0 and not (folder / 'onehot-parity.json').exists():
                reference = float(hard_evaluate(weights, jnp.asarray(states[ix:ix+1]), jnp.asarray(labels[ix:ix+1], jnp.int32)))
                tolerance = max(1e-5, 1e-4*abs(reference))
                if abs(value-reference) > tolerance:
                    raise ValueError(('one-hot trajectory differs from deployed anchor', value, reference))
                save(folder / 'onehot-parity.json', dict(onehot_loss=value, hard_loss=reference,
                     absolute_difference=abs(value-reference), tolerance=tolerance, finite_gradient=True))
            loss_sum += value
            for g in range(3):
                cumulative[g] += arrays[g]
        if i == start or (i + 1) % 8 == 0:
            save(folder / 'status.json', dict(phase='trajectory sensitivities', batches=i+1, target=128,
                 mean_loss=loss_sum/(2*(i+1)), active_seconds=time.monotonic()-begin, updated=now()))
            print(direction, 'sensitivity batch', i+1, 'mean loss', loss_sum/(2*(i+1)), flush=True)
        if (i + 1) % 8 == 0:
            write_npz(resume, batches=i+1, loss_sum=loss_sum,
                      **{f'gradient-{g}': cumulative[g] for g in range(3)})
        if i + 1 in (32, 64, 128):
            utility = []
            for g, code in enumerate(anchor):
                score = cumulative[g] / (2*(i+1))
                current = np.take_along_axis(score, code[..., None], axis=-1)
                utility.append(current - score)
            radius = max(1, int(RADII[direction] * {32: .5, 64: .75, 128: 1.}[i+1]))
            codes, estimate, distance = project(space, price, anchor, utility, groups, radius)
            save(folder / f'proposal-{i+1}.json', dict(direction=direction, batches=i+1,
                 codes=[c.tolist() for c in codes], predicted=dict(zip(FIELDS, estimate.tolist())),
                 hamming_changes=distance, radius=radius, mean_anchor_loss=loss_sum/(2*(i+1))))
    save(folder / 'complete.json', dict(direction=direction, batches=128, finite=True,
         anchor_checkpoint_sha256=p['previous_selected_final']['checkpoint_sha256'], completed=now()))


def collect():
    p = guard()
    from secure_diff_nas.io import read, save, sha
    candidates, origins = {}, {}
    for direction in DIRECTIONS:
        for step in (32, 64, 128):
            q = read(WORK / 'sensitivity' / direction / f'proposal-{step}.json')
            if not q['hamming_changes']:
                continue
            digest = hashlib.sha256(json.dumps(q['codes'], separators=(',', ':')).encode()).hexdigest()[:20]
            candidates[digest] = q['codes']
            origins.setdefault(digest, []).append(q)
    if not candidates:
        raise RuntimeError('No novel feasible local circuit; inspect sensitivity results')
    roster = dict(candidates=candidates, origins=origins, source_protocol_sha256=sha(WORK/'protocol.json'))
    path = WORK / 'local-roster.json'
    if path.exists() and read(path) != roster:
        raise ValueError('Frozen local candidate roster changed')
    save(path, roster)
    return candidates


def runtime(final=False):
    p = guard()
    from secure_diff_nas.io import read, sha
    p['candidates'] = dict(read(WORK / 'local-roster.json')['candidates'])
    p['candidates'][p['anchor_key']] = p['anchor_codes']
    if final:
        gate = read(WORK / 'final-freeze.json')
        if any(sha(name) != digest for name, digest in gate['artifacts'].items()):
            raise ValueError('Final plaintext gate changed')
    return p


def checkpoint_record(p, key, step):
    from secure_diff_nas.io import read, sha
    if key == 'fssdm-aligned':
        meta = p['aligned_fssdm_final']
    elif key == p['anchor_key']:
        meta = p['previous_selected_final']
    elif step == 600:
        meta = read(WORK / 'pilots' / key / 'complete.json')
    else:
        meta = read(WORK / 'checkpoints' / key / f'step-{step}.json')
    if meta['updates'] != step or sha(meta['checkpoint']) != meta['checkpoint_sha256']:
        raise ValueError('Local candidate checkpoint provenance mismatch')
    return meta


def refit_module(final=False):
    path = ROOT / 'implement-stage/cifar10_four_candidate_refit.py'
    spec = importlib.util.spec_from_file_location('local_refit_reuse', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.WORK = WORK / 'final-50000' if final else WORK
    mod.N = 50000 if final else N_DEV
    mod.DEV_SEED = FINAL_SEED if final else DEV_SEED
    mod.guard = lambda: runtime(final)
    mod.checkpoint_record = checkpoint_record
    mod.WORK.mkdir(parents=True, exist_ok=True)
    link = mod.WORK / 'classifier.pt'
    if not link.exists():
        link.symlink_to((BASE / 'classifier.pt').resolve())
    return mod


def adapt(key):
    p = runtime()
    import jax
    import numpy as np
    from flax import serialization
    from secure_diff_nas.all_approx import checkpoint, save_checkpoint
    from secure_diff_nas.io import read, save, sha
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import prepare_stage, Batches
    from secure_diff_nas.fair_ddpm_train import atomic_state, write_status
    from secure_diff_nas.model import Backbone
    folder = WORK / 'pilots' / key
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        checkpoint_record(p, key, 600)
        return
    cfg = setup()
    bb = Backbone(cfg)
    predict = forward_model(bb, 'selected', p['candidates'][key])
    seed = p['adaptation']['seed']
    state, update = prepare_stage('terminal', predict, bb, checkpoint(p['previous_selected_final']['checkpoint']), seed)
    data = Batches(cfg, bb, seed)
    resume = folder / 'terminal.msgpack'
    start = 0
    if resume.exists():
        state, start = serialization.from_bytes((state, 0), resume.read_bytes())
    begin = time.monotonic()
    write_status(folder, start, 600, 0., phase='compile/adapt')
    for i in range(int(start), 600):
        state, loss = update(state, *data.batch('terminal', i))
        values = np.asarray(loss)
        if not np.isfinite(values).all():
            raise FloatingPointError((key, i, values))
        if i == start or (i+1) % 100 == 0:
            write_status(folder, i+1, 600, time.monotonic()-begin, phase='terminal adaptation', loss=values.tolist())
            print(key, 'adapt', i+1, values.tolist(), flush=True)
        if (i+1) % 100 == 0:
            atomic_state(resume, (state, i+1))
    dest = folder / 'weights.npz'
    save_checkpoint(dest, state[2])
    save(folder / 'complete.json', dict(checkpoint=str(dest), checkpoint_sha256=sha(dest), updates=600,
         source_sha256=p['previous_selected_final']['checkpoint_sha256'], seed=seed,
         codes=p['candidates'][key], scope='screening adaptation; not fair final retraining', completed=now()))


def jobs(action, keys, step=None, final=False):
    from secure_diff_nas.cifar10_campaign import COMPILER_FLAGS
    from secure_diff_nas.io import save
    available = queue.Queue()
    for gpu in GPUS:
        available.put(gpu)
    def one(key):
        gpu = available.get()
        try:
            cpu = (gpu - 1) * 16
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE='false',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', XLA_FLAGS=COMPILER_FLAGS)
            cmd = ['taskset', '-c', f'{cpu}-{cpu+15}', METRICS if action == 'score' else sys.executable,
                   '-u', str(Path(__file__).resolve()), action, '--key', key]
            if step is not None:
                cmd += ['--step', str(step)]
            if final:
                cmd += ['--final']
            name = f'{action}-{step or 0}-{key}' + ('-final' if final else '')
            log = WORK / 'logs' / (name + '.log')
            log.parent.mkdir(exist_ok=True)
            save(log.with_suffix('.launch.json'), dict(command=cmd, gpu=gpu, started=now()))
            with log.open('a') as handle:
                code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f'{name} exited {code}; see {log}')
            print('Completed', name, flush=True)
            return key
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


def compare(keys, step, final=False):
    from secure_diff_nas.io import read, save, table
    root = WORK / 'final-50000' if final else WORK
    baseline = read(root / 'development/20000/fssdm-aligned/images.metrics.json')
    target = dict(fid=.95*baseline['fid_std'], kid=.95*baseline['kid'], class_acc=baseline['class_acc']+.01)
    rows = []
    for key in keys:
        q = read(root / 'development' / str(step) / key / 'images.metrics.json')
        gaps = [max(q['fid_std']/target['fid']-1, 0.), max(q['kid']/target['kid']-1, 0.),
                max((target['class_acc']-q['class_acc'])/.01, 0.)]
        rows.append(dict(key=key, fid=q['fid_std'], kid=q['kid'], class_acc=q['class_acc'],
                         meets_all_quality_targets=not any(gaps), max_target_gap=max(gaps),
                         sum_target_gap=sum(gaps), n=q['n'], seed=q['seed']))
    rows.sort(key=lambda x: (x['max_target_gap'], x['sum_target_gap'], x['fid'], x['key']))
    tag = 'final' if final else str(step)
    table(root / f'comparison-{tag}.csv', rows)
    result = dict(reference=baseline, targets=target, rows=rows,
                  scope='paired frozen final evaluation' if final else 'development selection', completed=now())
    save(root / f'comparison-{tag}.json', result)
    return rows


def run():
    p = guard()
    from secure_diff_nas.io import read, save, sha
    with (WORK / 'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='running', started=now(), completed=[], targets=p['quality_targets'])
        def phase(label):
            state.update(phase=label, updated=now())
            save(WORK / 'status.json', state)
        try:
            phase('four-direction trajectory sensitivity search')
            jobs('sensitivity', DIRECTIONS)
            state['completed'].append('sensitivity-search')
            candidates = collect()
            phase('development references')
            for action in ('sample', 'score'):
                jobs(action, ['fssdm-aligned', p['anchor_key']], 20000)
            phase('600-update adaptation of local proposals')
            jobs('adapt', list(candidates))
            state['completed'].append('candidate-adaptation')
            phase('development quality screening of local proposals')
            for action in ('sample', 'score'):
                jobs(action, list(candidates), 600)
            rows = compare(list(candidates), 600)
            chosen = [row['key'] for row in rows[:4]]
            selection = dict(keys=chosen, rows=rows, official_test_used=False,
                             rule='joint target violations, then FID', completed=now())
            path = WORK / 'screening-selection.json'
            if path.exists() and read(path)['keys'] != chosen:
                raise ValueError('Previously frozen local screening selection differs')
            save(path, selection)
            state['completed'].append('candidate-screening')
            phase('matched 20000-update retraining')
            state['finalists'] = chosen
            save(WORK / 'status.json', state)
            jobs('train', chosen, 20000)
            state['completed'].append('matched-retraining')
            phase('20000-update development comparison')
            for action in ('sample', 'score'):
                jobs(action, chosen, 20000)
            rows = compare(chosen + [p['anchor_key'], 'fssdm-aligned'], 20000)
            winner = next(row['key'] for row in rows if row['key'] in chosen + [p['anchor_key']])
            rp = runtime()
            final_keys = [winner, 'fssdm-aligned']
            artifacts = dict(p['artifacts'])
            for key in final_keys:
                meta = checkpoint_record(rp, key, 20000)
                artifacts[meta['checkpoint']] = meta['checkpoint_sha256']
            artifacts[str(WORK / 'local-roster.json')] = sha(WORK / 'local-roster.json')
            artifacts[str(WORK / 'comparison-20000.json')] = sha(WORK / 'comparison-20000.json')
            gate = dict(winner=winner, n=50000, seed=FINAL_SEED, artifacts=artifacts,
                        targets=p['quality_targets'], architecture_selection_after_access=False)
            path = WORK / 'final-freeze.json'
            if path.exists() and read(path) != gate:
                raise ValueError('Final architecture changed after gate freeze')
            save(path, gate)
            state['completed'].append('final-architecture-freeze')
            phase('paired 50000-image frozen final evaluation')
            for action in ('sample', 'score'):
                jobs(action, final_keys, 20000, final=True)
            final_rows = compare(final_keys, 20000, final=True)
            winner_result = next(row for row in final_rows if row['key'] == winner)
            save(WORK / 'result.json', dict(winner=winner, final_rows=final_rows,
                 all_quality_targets_met=winner_result['meets_all_quality_targets'],
                 secure_budget_validation='pending actual final-weight request; estimates only',
                 budgets=p['budgets'], completed=now()))
            state.update(status='complete', phase='plaintext search and final evaluation complete',
                         all_quality_targets_met=winner_result['meets_all_quality_targets'], updated=now())
            save(WORK / 'status.json', state)
        except Exception as error:
            state.update(status='failed', error=str(error), updated=now())
            save(WORK / 'status.json', state)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['register', 'run', 'sensitivity', 'adapt', 'train', 'sample', 'score'])
    parser.add_argument('--key')
    parser.add_argument('--step', type=int)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    if args.action in ('register', 'run'):
        globals()[args.action]()
    elif args.action == 'sensitivity':
        sensitivity(args.key)
    elif args.action == 'adapt':
        adapt(args.key)
    else:
        module = refit_module(args.final)
        getattr(module, args.action)(args.key, args.step)
