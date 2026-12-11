"""Rank measured feasible routes on held-out FID and evaluate frozen models on test."""
import argparse
import fcntl
import hashlib
import time
from pathlib import Path

import numpy as np

from .io import read, save, sha, table
from .joint_fss_space import (BUDGET_FRACTIONS, COST_FIELDS, FORMAL, OLD, OUT, PILOT_UPDATES, START,
                              TEST_SEEDS, VAL_SEEDS, Space)


def roster():
    from .all_approx import cfg_data
    anchor=OUT/'cost-anchor-fssdm.json' if cfg_data().get('dataset')=='cifar10' else OUT/'secure/official.json'
    architectures={}; ranks={}
    for rank in range(4):
        config=read(OUT/f"search-{rank}/result.json")
        if config["source_sha256"]!=sha(START) or config["baseline"]!=sha(anchor):
            raise ValueError("Mismatched search provenance")
        codes=config["codes"]
        if codes is None: raise ValueError("Search did not output an architecture")
        Space().validate(codes)
        key=hashlib.sha256(b"".join(np.asarray(c,np.uint8).tobytes() for c in codes)).hexdigest()[:20]
        if key in architectures and codes!=architectures[key]: raise ValueError("Route digest collision")
        architectures[key]=codes; ranks[str(rank)]=key
    save(OUT/"roster.json",dict(keys=list(architectures),architectures=architectures,ranks=ranks))


def inputs(split,key):
    from .all_approx import cfg_data
    cfg=cfg_data()
    selection_split="selection_holdout" if "selection_holdout" in cfg else "validation"
    if split==selection_split:
        if key not in read(OUT/"roster.json")["keys"]: raise ValueError(key)
        folder=OUT/"pilots"/key; role="selected"; seeds=VAL_SEEDS
    elif split=="test":
        gate=read(OUT/"test-ready.json")
        if gate["selection_sha256"]!=sha(OUT/"selection.json") or key not in gate["checkpoints"]:
            raise ValueError("Test requires the frozen architecture and completed paired weights")
        if cfg.get('dataset')=='cifar10':
            from .cifar10_frozen import validate_manifest
            validate_manifest(OUT/'test-ready.json')
        folder=OUT/key; role='official' if key.startswith('official-') else 'selected'; seeds=TEST_SEEDS
    else: raise ValueError(split)
    meta=read(folder/"complete.json"); w=Path(meta["checkpoint"])
    if (meta["source_sha256"]!=sha(START) or sha(w)!=meta["checkpoint_sha256"] or
            (split=="test" and gate["checkpoints"][key]!=sha(w)) or
            meta["updates"]!=(int(cfg.get("candidate_adaptation_updates",PILOT_UPDATES))
                              if split==selection_split else int(cfg.get("formal_retrain_updates",7100)))):
        raise ValueError("Checkpoint does not match the evaluation split")
    return role,w,meta["codes"],seeds,OUT/"evaluation"/split/key


def images(split,key):
    import jax
    import jax.numpy as jnp
    from .all_approx import GRID, PREV, cfg_data, checkpoint, indices, write_npz
    from .datasets import generation_plan
    from .joint_fss_routes import forward_model
    from .joint_fss_train import trajectory
    from .model import Backbone, noise
    role,weight,codes,seeds,folder=inputs(split,key); folder.mkdir(parents=True,exist_ok=True)
    cfg=cfg_data(); ids,reference_labels=indices(cfg,split)
    expected=int(cfg["selection_holdout"] if split=="selection_holdout" else cfg.get("test_size",10000))
    if len(ids)!=expected: raise ValueError(f"Wrong split size: {len(ids)} != {expected}")
    plan=generation_plan(cfg,split,reference_indices=ids,
                         count=int(cfg["final_n"]) if split=="test" else len(ids))
    sample_ids,sample_labels=plan["generation_ids"],plan["labels"]
    bb=Backbone(cfg); model=forward_model(bb,role,codes)
    run=trajectory(model,bb)
    sample=jax.jit(lambda w,x,y:run(w,x,y)[:,-1])
    weights=checkpoint(weight)
    for seed in seeds:
        dest=folder/f"seed-{seed}.npz"
        if dest.exists(): continue
        result=[]
        for off in range(0,len(sample_ids),32):
            ii,yy=sample_ids[off:off+32],sample_labels[off:off+32]; n=len(ii)
            ii=np.pad(ii,(0,32-n),mode="edge"); yy=np.pad(yy,(0,32-n),mode="edge")
            imgs=np.asarray(sample(weights,noise(seed,ii,bb.image_shape),jnp.asarray(yy,jnp.int32)))[:n]
            if bb.spec.channels==1: imgs=imgs[...,0]
            if not np.isfinite(imgs).all(): raise ValueError("Nonfinite five-step images")
            result.append(np.clip((imgs+1)*.5,0,1))
        write_npz(dest,images=np.concatenate(result),labels=sample_labels,generation_ids=sample_ids,
                  reference_indices=ids,seed=seed,
                  timesteps=GRID,previous_timesteps=PREV,checkpoint_sha256=sha(weight))
    save(folder/"generated.json",dict(seeds=seeds,images=len(sample_ids),reference_images=len(ids),
                                      checkpoint_sha256=sha(weight),split=split))


def score(split,key):
    from .cli import config
    from .metrics import Extractors, score_file
    role,w,codes,seeds,folder=inputs(split,key)
    from .all_approx import cfg_data
    cfg=cfg_data()
    base=OUT/"metric-inputs"; base.mkdir(exist_ok=True); cfg["run_dir"]=str(base)
    results=[]
    with (base/"cache.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        clf=base/"classifier.pt"
        if not clf.exists(): clf.symlink_to((OUT/"classifier.pt").resolve())
        if split=="test":
            manifest=base/"frozen_manifest.json"
            if not manifest.exists(): manifest.symlink_to((OUT/"test-ready.json").resolve())
            access=base/"test_access.json"
            if not access.exists(): save(access,dict(manifest_sha256=sha(manifest)))
        cifar=cfg.get('dataset')=='cifar10'
        extractor=None if cifar else Extractors(cfg,False)
        for seed in seeds:
            src=folder/f"seed-{seed}.npz"
            with np.load(src) as pack:
                if str(pack["checkpoint_sha256"])!=sha(w): raise ValueError("Images and weights differ")
            out=src.with_suffix(".metrics.json")
            if out.exists():result=read(out)
            elif cifar:
                from .cifar10_metrics import score_archive
                result=score_archive(cfg,src,split)
            else:result=score_file(cfg,src,split,False,extractor)
            results.append(result)
    save(folder/"mean.json",dict(metrics={m:float(np.mean([r[m] for r in results]))
                         for m in ("fid_std","class_acc","kid")},seeds=seeds,split=split,n=results[0]["n"],
                         checkpoint_sha256=sha(w),individual=results))


def choose():
    from .all_approx import cfg_data
    cfg=cfg_data()
    heldout="selection_holdout" if "selection_holdout" in cfg else "validation"
    roster=read(OUT/"roster.json")
    if cfg.get('dataset')=='cifar10':caps=read(OUT/'budget.json')['budgets']
    else:
        ref=read(OUT/"secure/official.json")["metrics"]
        caps={k:v*ref[k] for k,v in zip(COST_FIELDS,BUDGET_FRACTIONS)}
    rows=[]
    for key in roster["keys"]:
        quality=read(OUT/"evaluation"/heldout/key/"mean.json")
        cipher=read(OUT/"secure"/("pilot-"+key+".json"))
        if quality["checkpoint_sha256"]!=cipher["meta"]["checkpoint_sha256"]: raise ValueError(key)
        m=cipher["metrics"]
        rows.append(dict(key=key,validation_fid=quality["metrics"]["fid_std"],
                         feasible=all(m[k]<=caps[k] for k in COST_FIELDS),**m))
    eligible=[r for r in rows if r["feasible"]]
    best=min(eligible,key=lambda r:(r["validation_fid"],r["key"])) if eligible else None
    table(OUT/"candidates.csv",rows)
    save(OUT/"selection.json",dict(feasible=bool(best),key=best and best["key"],
          codes=best and roster["architectures"][best["key"]],budgets=caps,candidates=rows,pilot_updates=PILOT_UPDATES,
          official_test_used=False,checkpoint=sha(START),stage="measured five-budget gate, then minimum validation FID"))


def freeze_test():
    from .all_approx import cfg_data
    cfg=cfg_data()
    arms=["official"]
    if read(OUT/"selection.json")["feasible"]: arms.append("selected")
    if cfg.get('dataset')=='cifar10':
        for arm in ('uniform','location','timestep'):
            path=OUT/'ablations'/arm/'selection.json'
            if not path.exists():raise ValueError('all ablation selections must be frozen before test access')
            if read(path)['feasible']:arms.append(arm)
    cases={}
    for arm in arms:
        for seed in FORMAL:
            key=f"{arm}-{seed}"; entry=read(OUT/key/"complete.json")
            if entry["updates"]!=int(cfg_data().get("formal_retrain_updates",7100)) or entry["seed"]!=seed or entry["source_sha256"]!=sha(START):
                raise ValueError(key)
            if cfg.get('dataset')=='cifar10':
                choice=OUT/'selection.json' if arm=='selected' else OUT/'ablations'/arm/'selection.json'
                codes=None if arm=='official' else read(choice)['codes']
                if entry['codes']!=codes:raise ValueError('formal circuit differs from selection: '+key)
            cases[key]=sha(entry["checkpoint"])
    manifest=dict(checkpoints=cases,selection_sha256=sha(OUT/"selection.json"),
                  seeds=TEST_SEEDS,source=sha(START))
    if cfg.get('dataset')=='cifar10':
        from . import cifar10_metrics
        manifest.update(arms=arms,budget_sha256=sha(OUT/'budget.json'),
             selections={arm:sha(OUT/'ablations'/arm/'selection.json') for arm in ('uniform','location','timestep')},
             metric_source_sha256=sha(cifar10_metrics.__file__),protocol='Clean-FID/KID cifar10/train/clean; 50000 samples per seed',
             training_seeds=FORMAL,selection_sampling_seeds=VAL_SEEDS)
        files=[OUT/'budget.json',OUT/'new-prices.json',OUT/'roster.json',OUT/'classifier.pt',
               Path(cfg['profile_manifest']),Path(cfg['diffusion_schedule']),Path(cfg['operator_coefficients']),
               Path(cfg['split_indices']),OUT/'fair/cost-targets.json',OUT/'selection.json']
        files += [OUT/'ablations'/arm/'selection.json' for arm in ('uniform','location','timestep')]
        from .cifar10_metric_reference import reference_directory
        files += [reference_directory(cfg)/'reference.json',reference_directory(cfg)/'cifar10-train-clean-features.npy']
        files += [Path(__file__).parent/name for name in ('cifar10_metrics.py','cifar10_metric_reference.py','joint_fss_routes.py',
                  'joint_fss_evaluate.py','cifar10_q24.py','cifar10_campaign.py','cifar10_frozen.py',
                  'joint_fss_space.py','cifar10_search.py','model.py','operators.py','datasets.py')]
        import os
        files += [Path(os.environ['FDM_CONFIG'])]
        files += [OUT/key/'complete.json' for key in cases]
        manifest['artifacts']={str(path):sha(path) for path in files}
    path=OUT/'test-ready.json'
    if path.exists() and read(path)!=manifest:raise ValueError('the frozen test manifest cannot be changed')
    save(path,manifest)


def report():
    choice=read(OUT/"selection.json"); selected=choice["feasible"]
    rows=[]; costs={}; quality={}
    for arm in (["official","selected"] if selected else ["official"]):
        costs[arm]=read(OUT/"secure"/(arm+".json"))["metrics"]
        for s in FORMAL:
            d=read(OUT/f"evaluation/test/{arm}-{s}/mean.json")
            rows.append(dict(arm=arm,seed=s,**d["metrics"]))
        quality[arm]={k:float(np.mean([r[k] for r in rows if r["arm"]==arm]))
                      for k in ("fid_std","kid","class_acc")}
    table(OUT/"test-results.csv",rows)
    passed=selected and all(costs["selected"][k]<=choice["budgets"][k] for k in COST_FIELDS)
    save(OUT/"report.json",dict(completed=time.strftime("%FT%T%z"),feasible_candidate=selected,
         final_quality=quality,final_secure_costs=costs,secure_training_seed=3342,
         final_costs_pass=passed,final_fid_target=.5*quality["official"]["fid_std"],
         all_six_targets=bool(passed and quality["selected"]["fid_std"]<=.5*quality["official"]["fid_std"]),
         training_seeds=FORMAL,test_sampling_seeds=TEST_SEEDS))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["roster","val-images","val-score","test-images","test-score","select","freeze-test","report"])
    p.add_argument("key",nargs="?")
    a=p.parse_args()
    actions={"roster":roster,"select":choose,"freeze-test":freeze_test,"report":report}
    if a.task in actions: actions[a.task]()
    else:
        split,action=a.task.split("-")
        from .all_approx import cfg_data
        cfg=cfg_data()
        heldout="selection_holdout" if "selection_holdout" in cfg else "validation"
        (images if action=="images" else score)(heldout if split=="val" else "test",a.key)
