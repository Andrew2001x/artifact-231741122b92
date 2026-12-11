"""Five-step students with explicit non-native circuits at every nonlinear site."""
import argparse
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .architecture import init_student, prune_sets
from .cli import config
from .datasets import dataset_spec, generation_plan, load_dataset
from .io import read, save, sha, table
from .model import Backbone, Routes, noise, schedule
from .operators import Arithmetic
from .search import Sampler

GRID, PREV = schedule(5)
MODELS = {
    "pruned": (32, 2, "decoder", "e_secant"),
    "pow_pruned": (32, 2, "decoder", "e_pow4"),
    "shallow": (32, 1, "decoder", "e_pow4"),
    "slim": (24, 1, "decoder", "e_pow4"),
    "tiny": (16, 1, "decoder", "e_pow4"),
}


def cfg_data():
    return config(Path(os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml")))


_BASE_CFG=cfg_data()
ROOT=Path(_BASE_CFG.get("student_run_dir","results/all_approx"))
OLD=Path(_BASE_CFG.get("base_artifact_dir","results"))
TRAIN_STATES=Path(_BASE_CFG.get("teacher_cache_path",ROOT/"teacher50-states.npz"))
SPLIT_INDICES=Path(_BASE_CFG.get("split_indices",OLD/"split_indices.npz"))
OPERATOR_COEFFICIENTS=Path(_BASE_CFG.get("operator_coefficients",OLD/"operator_coefficients.json"))


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def checkpoint(path):
    from flax.traverse_util import unflatten_dict
    with np.load(path) as pack:
        return unflatten_dict({tuple(k.split("/")): pack[k] for k in pack.files})


def save_checkpoint(path, weights):
    from flax.traverse_util import flatten_dict
    write_npz(path, **{"/".join(k): np.asarray(v) for k, v in flatten_dict(weights).items()})


def model_spec(name):
    if name == "native_control":
        return dict(name=name, width=32, depth=2, drop=[],
                    policy=dict(silu="native", exp="native", recip="native", norm="native"))
    w, d, mask, exp = MODELS[name]
    return dict(name=name, width=w, depth=d, drop=prune_sets(d)[mask],
                policy=dict(silu="s_gate", exp=exp, recip="r_secant", norm="g_quadratic"))


def network(bb, name):
    if name == "native_control":
        return bb.teacher
    spec = model_spec(name)
    coeff = read(OPERATOR_COEFFICIENTS)
    coeff["e_pow4"] = {"kind":"pow4"}
    routes = Routes(coeff, {"*": spec["policy"]}, drop=spec["drop"])
    routes.ops = Arithmetic(jnp, parallel_lookup=True)
    return bb.model(routes, {"base_channels":spec["width"], "num_res_blocks":spec["depth"]})


def initial(bb, name, net):
    if name == "native_control":
        return bb.weights
    spec = model_spec(name)
    if name in ("pruned","pow_pruned"):
        return checkpoint(OLD/"arch_ablation/architecture_static/adapted.npz")
    empty = Routes(read(OPERATOR_COEFFICIENTS), {}, drop=spec["drop"])
    _, weights = init_student(bb, empty, spec["width"], spec["depth"])
    if name == "shallow":
        from flax.traverse_util import flatten_dict, unflatten_dict
        source = flatten_dict(checkpoint(OLD/"architecture/A32d1_all/adapted.npz"))
        target = flatten_dict(weights)
        assert all(source[k].shape == v.shape for k,v in target.items())
        weights = unflatten_dict({k:source[k] for k in target})
    return weights


def trajectory(net, alpha, times, previous, keep_states=False):
    grid = (jnp.asarray(times), jnp.asarray(alpha[times]), jnp.asarray(alpha[previous]))
    @jax.jit
    def run(weights, x, y):
        def transition(current, entry):
            t, a, ap = entry
            pred = net.apply({"params":weights}, current, jnp.full(y.shape,t,jnp.int32), y)
            out, _ = Sampler._ddim(current, pred, a, ap)
            return out, out if keep_states else None
        return jax.lax.scan(transition, x, grid)
    return run


def teacher_cache():
    cfg = cfg_data()
    bb = Backbone(cfg)
    _, labels = load_dataset(cfg,"train")
    with np.load(SPLIT_INDICES) as s:
        pool=s["classifier_train"]
        rng=np.random.default_rng(90143)
        count=int(cfg.get("teacher_cache",32768))
        if bb.spec.name=="cifar10":
            classes=bb.spec.num_classes
            quotas=np.full(classes,count//classes,dtype=int);quotas[:count%classes]+=1
            ids=np.concatenate([rng.choice(pool[labels[pool]==c],quotas[c],replace=False) for c in range(classes)])
            ids=rng.permutation(ids)
        else:
            ids=rng.permutation(pool)[:count]
        assert not any(np.intersect1d(ids,s[k]).size for k in
                       ('pilot','calibration','validation','architecture_fit','selection_holdout') if k in s.files)
    times, previous = schedule(50)
    indices = [list(previous).index(t) for t in PREV]
    run = trajectory(bb.teacher, bb.alpha, times, previous, True)
    if TRAIN_STATES.exists():
        meta = read(TRAIN_STATES.with_suffix(".json"))
        assert meta["file_sha256"] == sha(TRAIN_STATES) and meta["release"] == cfg["release_sha256"]
        return
    batches = []
    cache_batch=int(cfg.get('teacher_cache_batch',8 if bb.spec.name=='cifar10' else 64))
    for off in range(0,len(ids),cache_batch):
        ii = ids[off:off+cache_batch]
        x = noise(90144,ii,bb.image_shape)
        _, states = run(bb.weights,x,jnp.asarray(labels[ii],jnp.int32))
        chosen = jnp.concatenate((x[None],states[jnp.asarray(indices)]),axis=0)
        arr = np.asarray(chosen).swapaxes(0,1)
        if not np.isfinite(arr).all(): raise FloatingPointError("nonfinite teacher")
        batches.append(arr)
        if off % 4096 == 0: print("teacher cases",off,flush=True)
    write_npz(TRAIN_STATES, states=np.concatenate(batches), ids=ids, labels=labels[ids])
    save(TRAIN_STATES.with_suffix(".json"),dict(n=len(ids),class_counts=np.bincount(labels[ids],minlength=bb.spec.num_classes).tolist(),
         times=times.tolist(),student_times=GRID.tolist(),
         endpoints=PREV.tolist(),seed=90144,release=cfg["release_sha256"],file_sha256=sha(TRAIN_STATES)))


def group_path(name, seed):
    return ROOT/"students"/name/f"seed{seed}"


def generate(net, weights, alpha, ids, labels, seed, path, steps=5, batch=32, image_shape=(28,28,1),
             reference_indices=None, checkpoint_sha256=None):
    times, previous = schedule(steps)
    run = trajectory(net,alpha,times,previous)
    ids=np.asarray(ids,dtype=np.uint32)
    labels=np.asarray(labels,dtype=np.int32)
    if len(ids)!=len(labels): raise ValueError("generation IDs and labels differ in length")
    if len(np.unique(ids))!=len(ids): raise ValueError("generation IDs must be unique within a run")
    explicit_generation_ids=reference_indices is not None
    if reference_indices is None: reference_indices=ids.astype(np.int32)
    images = []
    for off in range(0,len(ids),batch):
        ii, yy = ids[off:off+batch],labels[off:off+batch]
        n = len(ii)
        ii=np.pad(ii,(0,batch-n),mode="edge")
        yy=np.pad(yy,(0,batch-n),mode="edge")
        x,_ = run(weights,noise(seed,ii,image_shape),jnp.asarray(yy,jnp.int32))
        output=np.asarray(x)[:n]
        if output.shape[-1]==1: output=output[...,0]
        if not np.isfinite(output).all(): raise FloatingPointError("nonfinite DDIM output")
        images.append(np.clip((output+1)*.5,0,1))
    fields=dict(images=np.concatenate(images),labels=labels,
                reference_indices=np.asarray(reference_indices,dtype=np.int32),seed=seed,
                timesteps=times,previous_timesteps=previous)
    if explicit_generation_ids: fields["generation_ids"]=ids
    if checkpoint_sha256 is not None: fields['checkpoint_sha256']=str(checkpoint_sha256)
    write_npz(path,**fields)


def indices(cfg, split):
    if split == "test":
        _,labels=load_dataset(cfg,"test")
        return np.arange(len(labels),dtype=np.int32),labels
    with np.load(SPLIT_INDICES) as s: ids=s[split]
    _,labels=load_dataset(cfg,"train")
    return ids,labels[ids]


def train(name, seed, milestones):
    import optax
    from flax import serialization
    cfg=cfg_data(); bb=Backbone(cfg); net=network(bb,name)
    dest=group_path(name,seed); dest.mkdir(parents=True,exist_ok=True)
    weights=initial(bb,name,net)
    with np.load(TRAIN_STATES) as cache:
        states=cache["states"]; cache_labels=cache["labels"]
    real,labels=load_dataset(cfg,"train")
    with np.load(SPLIT_INDICES) as s:
        train_ids=s["classifier_train"]; valid=s["validation"]; pilot=s["pilot"]
    # Train on true forward noise and on the native teacher's matched next state.
    # The teacher starts at 981 and the five-step student at 801 from identical noise.
    # Later slots share the same integer times in both trajectories.
    optim=optax.chain(optax.clip_by_global_norm(1.0),optax.adamw(1.e-4,weight_decay=1.e-4))
    opt=optim.init(weights)
    @jax.jit
    def update(p,st,x,t,y,target,eta,a,ap):
        def objective(q):
            eps=net.apply({"params":q},x,t,y)
            xt,_=Sampler._ddim(x,eps,a,ap)
            coef=jnp.sqrt(1-ap)-jnp.sqrt(ap/a)*jnp.sqrt(1-a)
            traj_loss=jnp.mean(((xt[:24]-target)/jnp.maximum(jnp.abs(coef),0.01))**2)
            real_loss=jnp.mean((eps[24:]-eta)**2)
            return .8*traj_loss+.2*real_loss
        loss,grad=jax.value_and_grad(objective)(p)
        change,st=optim.update(grad,st,p)
        return optax.apply_updates(p,change),st,loss
    resume=dest/"resume.msgpack"; start=0
    if resume.exists():
        state=serialization.from_bytes({"weights":weights,"opt":opt,"step":0},resume.read_bytes())
        weights,opt,start=state["weights"],state["opt"],int(state["step"])
    batches=[]; begin=time.monotonic()
    def report(iteration):
        directory=dest/f"u{iteration}"; directory.mkdir(exist_ok=True)
        path=directory/"checkpoint.npz"
        if not path.exists(): save_checkpoint(path,weights)
        save(directory/"configuration.json",dict(**model_spec(name),seed=seed,updates=iteration,checkpoint=str(path),
             checkpoint_sha256=sha(path),teacher_sha256=cfg["release_sha256"],student_times=GRID.tolist(),
             previous=PREV.tolist(),teacher_steps=50))
        for split,ids in (("pilot",pilot),("validation",valid)):
            file=directory/f"{split}.npz"
            if not file.exists():
                if bb.spec.name=="cifar10":
                    plan=generation_plan(cfg,split,ids)
                    generate(net,weights,bb.alpha,plan["generation_ids"],plan["labels"],343,file,
                             image_shape=bb.image_shape,reference_indices=plan["reference_indices"])
                else:
                    generate(net,weights,bb.alpha,ids,labels[ids],343,file,image_shape=bb.image_shape)
    if start in milestones: report(start)
    for i in range(start,max(milestones)):
        rng=np.random.default_rng(np.random.SeedSequence([seed,i]))
        slot=int(rng.integers(5)); ti=int(GRID[slot]); a=bb.alpha[ti]; ap=bb.alpha[PREV[slot]]
        c=rng.integers(len(states),size=24); ids=rng.choice(train_ids,8,replace=False)
        eta=noise(seed*100000+i,ids,bb.image_shape)
        noisy=jnp.sqrt(a)*(jnp.asarray(real[ids],jnp.float32)/127.5-1)+jnp.sqrt(1-a)*eta
        x=jnp.concatenate((jnp.asarray(states[c,slot]),noisy))
        y=jnp.asarray(np.concatenate((cache_labels[c],labels[ids])),jnp.int32)
        weights,opt,loss=update(weights,opt,x,jnp.full((32,),ti,jnp.int32),y,states[c,slot+1],eta,a,ap)
        value=float(loss)
        if not np.isfinite(value): raise FloatingPointError(f"{name} diverged at {i}")
        if (i+1)%100==0:
            batches.append(dict(step=i+1,loss=value,elapsed_s=time.monotonic()-begin))
            print(name,seed,i+1,round(value,5),flush=True)
        if i+1 in milestones:
            tmp=resume.with_suffix(".tmp")
            tmp.write_bytes(serialization.to_bytes({"weights":weights,"opt":opt,"step":i+1}))
            tmp.replace(resume)
            report(i+1)
    if batches: table(dest/f"training-{start}-{max(milestones)}.csv",batches)


def sample(name, weights_path, split, seed, dest):
    if split=="test":
        f=read(ROOT/"frozen.json"); m=f["model"]
        if seed not in f["test_seeds"]: raise ValueError("unregistered test noise seed")
        if name!="native5":
            rec=read(weights_path.parent/"configuration.json")
            native_control=(name=="native_control" and f.get("matched_training_control")==name)
            if (rec["name"]!=name or (name!=m["name"] and not native_control)
                    or rec["seed"] not in ([m["seed"]] if native_control else f["training_seeds"])
                    or any(rec.get(k)!=m.get(k) for k in ("updates","warm_updates","image_updates"))
                    or rec["policy"]!=model_spec(name)["policy"] or sha(weights_path)!=rec["checkpoint_sha256"]
                    or (name==m["name"] and rec["seed"]==m["seed"] and rec["checkpoint_sha256"]!=m["checkpoint_sha256"])):
                raise ValueError("test checkpoint does not match frozen model family and training rule")
    cfg=cfg_data();bb=Backbone(cfg);ids,labels=indices(cfg,split)
    if name in ("native5","native50"):
        net,weights=bb.teacher,bb.weights
    else:
        net=network(bb,name);weights=checkpoint(weights_path)
    if dataset_spec(cfg).name=="cifar10":
        plan=generation_plan(cfg,split,ids)
        generate(net,weights,bb.alpha,plan["generation_ids"],plan["labels"],seed,dest,
                 50 if name=="native50" else 5,image_shape=bb.image_shape,
                 reference_indices=plan["reference_indices"])
    else:
        generate(net,weights,bb.alpha,ids,labels,seed,dest,50 if name=="native50" else 5,
                 image_shape=bb.image_shape)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("cache")
    tr=sub.add_parser("train");tr.add_argument("name",choices=(*MODELS,"native_control"));tr.add_argument("--seed",type=int,default=2342)
    tr.add_argument("--stops",type=int,nargs="+",default=[400,1200,3000])
    sp=sub.add_parser("sample");sp.add_argument("name",choices=(*MODELS,"native5","native50","native_control"))
    sp.add_argument("split",choices=("pilot","validation","test"));sp.add_argument("dest",type=Path)
    sp.add_argument("--weights",type=Path);sp.add_argument("--seed",type=int,default=343)
    args=p.parse_args()
    if args.action=="cache": teacher_cache()
    elif args.action=="train": train(args.name,args.seed,sorted(set(args.stops)))
    else: sample(args.name,args.weights,args.split,args.seed,args.dest)
