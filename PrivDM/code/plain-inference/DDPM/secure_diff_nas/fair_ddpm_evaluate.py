"""Paired validation denoising error and image metrics for the final independent test."""
import argparse
import fcntl
import hashlib
from pathlib import Path

import numpy as np

from .fair_ddpm_objective import OBJECTIVE_VERSION, VALIDATION_NOISE_SEED, VALIDATION_TIME_SEED
from .fair_ddpm_space import OUT
from .io import read, save, sha


def denoising_validation(case):
    from .fair_ddpm_denoise import fixed_denoising_mse
    arm,rank=case.split("-")
    if arm not in ("structure","retained","budget") or rank not in ("0","1","2","3"): raise ValueError(case)
    search_path=OUT/f"search-{rank}/done.json"
    search=read(search_path)
    if search["objective_version"]!=OBJECTIVE_VERSION: raise ValueError("Search objective mismatch")
    source={"structure":"native-3341","retained":f"search-{rank}","budget":f"budget-{rank}"}[arm]
    weight=OUT/source/"weights.npz"
    role,codes=("official",None) if arm=="budget" else ("selected",search["codes"])
    record=fixed_denoising_mse(weight,role,codes,"validation",VALIDATION_TIME_SEED,VALIDATION_NOISE_SEED)
    if record["checkpoint_sha256"]!=read(weight.parent/"done.json")["checkpoint_sha256"]:
        raise ValueError("Denoising validation checkpoint mismatch")
    save(OUT/"mse-validation"/(case+".json"),dict(case=case,objective_version=OBJECTIVE_VERSION,
         search_sha256=sha(search_path),source=source,**record))
    print(case,"paired validation noise MSE",record["mse"],flush=True)


def inputs(case):
    """Image generation and scoring start after selection and all formal training."""
    gate=OUT/"final-test-ready.json"
    if not gate.exists(): raise RuntimeError("Final image evaluation is not open")
    receipt=read(gate)
    if receipt["objective_version"]!=OBJECTIVE_VERSION or receipt["freeze_sha256"]!=sha(OUT/"freeze.json"):
        raise ValueError("Final image evaluation manifest changed")
    name,ident=case.rsplit("-",1); number=int(ident)
    codes=None; role="selected"
    if name in ("winner-retained","winner-budget") and number==0:
        key="retained" if name=="winner-retained" else "budget"
        result=read(OUT/"freeze.json")[key]
        weight=Path(result["weight"])
        expected=result["quality"]["checkpoint_sha256"]
        if key=="retained": codes=result["codes"]
        else: role="official"
    else:
        group,role=name.split("_")
        if group not in ("shared","trained") or role not in ("official","uniform","selected") or number not in (3342,3343,3344):
            raise ValueError(case)
        weight=OUT/(("native" if group=="shared" else role)+f"-{number}")/"weights.npz"
        expected=receipt["final_weights"][weight.parent.name]
        if role=="selected": codes=read(OUT/"freeze.json")["codes"]
    if expected!=read(weight.parent/"done.json")["checkpoint_sha256"] or expected!=sha(weight):
        raise ValueError("Final weight digest changed")
    return "test",role,weight,codes,(8341,8342,8343)


def generate(case):
    import jax
    import jax.numpy as jnp
    from .all_approx import cfg_data, checkpoint, indices, write_npz
    from .fair_ddpm_routes import predictor
    from .model import Backbone, noise, schedule
    from .search import Sampler
    split,role,weight,codes,seeds=inputs(case)
    cfg=cfg_data(); ids,labels=indices(cfg,split)
    if len(ids)!=10000: raise ValueError("Expected all official test images")
    bb=Backbone(cfg); forward=predictor(bb,role,codes); w=checkpoint(weight)
    grid,previous=schedule(5)
    @jax.jit
    def sample(w,x,y):
        def transition(x,entry):
            t,a,ap=entry
            pred=forward(w,x,jnp.full(y.shape,t,jnp.int32),y)
            return Sampler._ddim(x,pred,a,ap)[0],None
        return jax.lax.scan(transition,x,(jnp.asarray(grid),jnp.asarray(bb.alpha[grid]),
                                           jnp.asarray(bb.alpha[previous])))[0]
    folder=OUT/"evaluation"/case; folder.mkdir(parents=True,exist_ok=True)
    for seed in seeds:
        dest=folder/f"seed-{seed}.npz"
        if dest.exists(): continue
        images=[]
        for off in range(0,len(ids),32):
            ii,yy=ids[off:off+32],labels[off:off+32]; n=len(ii)
            ii=np.pad(ii,(0,32-n),mode="edge"); yy=np.pad(yy,(0,32-n),mode="edge")
            out=np.asarray(sample(w,noise(seed,ii),jnp.asarray(yy,jnp.int32)))[:n,:,:,0]
            if not np.isfinite(out).all(): raise FloatingPointError(case)
            images.append(np.clip((out+1)*.5,0,1))
        write_npz(dest,images=np.concatenate(images),labels=labels,reference_indices=ids,seed=seed,
                  timesteps=grid,previous_timesteps=previous)
    save(folder/"generated.json",dict(case=case,split=split,weight=str(weight),sha256=sha(weight),
                                      seeds=seeds,sample_count=len(ids)))


def score(case):
    from .cli import config
    from .metrics import Extractors, score_file
    split,role,weight,codes,seeds=inputs(case)
    cfg=config(Path("secure_diff_nas/configs/mnist_search.yaml"))
    base=OUT/"metric-inputs"; base.mkdir(exist_ok=True)
    cfg["run_dir"]=str(base)
    folder=OUT/"evaluation"/case
    record=read(folder/"generated.json")
    if record["sha256"]!=sha(weight) or record["split"]!=split: raise ValueError(record)
    with (base/"cache.lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        cls=base/"classifier.pt"
        if not cls.exists(): cls.symlink_to(Path("results/classifier.pt").resolve())
        manifest=base/"frozen_manifest.json"
        if not manifest.exists(): manifest.symlink_to((OUT/"freeze.json").resolve())
        access=base/"test_access.json"
        if not access.exists(): save(access,{"manifest_sha256":sha(manifest)})
        if read(access)["manifest_sha256"]!=sha(OUT/"freeze.json"): raise ValueError("Freeze changed")
        ex=Extractors(cfg,False)
        for seed in seeds:
            src=folder/f"seed-{seed}.npz"
            if src.with_suffix(".metrics.json").exists(): continue
            # Populate each real-feature cache once, then allow independent fake scoring.
            with np.load(src) as pack:
                key=hashlib.sha256(pack["reference_indices"].tobytes()).hexdigest()[:16]
            cache=base/"feature_cache"/f"{split}_{key}_0.npz"
            if cache.exists(): fcntl.flock(fp,fcntl.LOCK_UN)
            print(case,seed,score_file(cfg,src,split,False,ex),flush=True)
            fcntl.flock(fp,fcntl.LOCK_UN)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=["generate","score","denoising"]);p.add_argument("case")
    a=p.parse_args()
    if a.task=="denoising": denoising_validation(a.case)
    elif a.task=="generate": generate(a.case)
    else: score(a.case)
