"""Seal a validated student and its exported Q24 tensors before new test sampling."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from export_weights import ROOT, positions, write_tensors
from matched_schedule import TIMESTEPS
from secure_diff_nas.io import read, save, sha


def export_checkpoint(meta):
    """Rebuild the Q24 bundle from the exact published FP32 checkpoint."""
    if sha(meta["checkpoint"]) != meta["checkpoint_sha256"]:
        raise ValueError("selected checkpoint digest mismatch")
    root=ROOT/"build/cipher-fixtures/all-approx"
    root.mkdir(parents=True,exist_ok=True)
    target=root/meta["checkpoint_sha256"]
    if not target.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            stage=Path(temporary)/"export"
            stage.mkdir()
            with np.load(meta["checkpoint"],allow_pickle=False) as f:
                values={k:f[k] for k in f.files}
            write_tensors(stage,values,meta["checkpoint_sha256"])
            np.save(stage/"position.npy",positions(TIMESTEPS,meta["width"]))
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if (target/"checkpoint.sha256").read_text().strip()!=meta["checkpoint_sha256"]:
        raise ValueError("exported digest mismatch")
    return target


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--speed-file",type=Path)
    p.add_argument("--export-only",action="store_true")
    p.add_argument("trials",type=Path,nargs="*")
    a=p.parse_args(); base=ROOT/"results/all_approx"
    frozen=base/"frozen.json"
    if a.export_only:
        if a.trials or a.speed_file:
            p.error("--export-only reads the existing selection")
        print(export_checkpoint(read(frozen)["model"]),flush=True)
        return
    if not a.trials or not a.speed_file:
        p.error("selection requires --speed-file and validation checkpoint directories")
    if frozen.exists():
        raise FileExistsError(f"already frozen: {frozen}")
    ref=read(base/"controls/native5/validation.metrics.json")
    speed=read(a.speed_file)
    ref_speed=speed["summary"]["native5"]
    candidates=[]
    for trial in a.trials:
        meta=read(trial/"configuration.json"); m=read(trial/"validation.metrics.json")
        name=meta["name"]
        if speed["digests"][name]!=meta["checkpoint_sha256"] or sha(meta["checkpoint"])!=meta["checkpoint_sha256"]:
            raise ValueError(f"timing and validation weights differ for {name}")
        sp=speed["summary"][name]
        strict=(m["n"]==ref["n"]==2000 and m["fid_std"]<ref["fid_std"] and m["kid"]<ref["kid"]
                and m["class_acc"]>ref["class_acc"] and sp["single_ms"]<ref_speed["single_ms"]
                and sp["batch32_images_s"]>ref_speed["batch32_images_s"])
        candidates.append(dict(trial=str(trial),model=meta,quality=m,speed=sp,passed=bool(strict)))
    winners=sorted((r for r in candidates if r["passed"]),key=lambda r:(r["quality"]["fid_std"],r["model"]["name"]))
    if not winners: raise ValueError("no student passed all five plaintext criteria")
    best=winners[0]; meta=best["model"]
    export_checkpoint(meta)
    save(frozen,dict(model=meta,validation=best["quality"],reference=ref,speed=best["speed"],
        speed_file=str(a.speed_file),speed_sha256=sha(a.speed_file),candidates=candidates,
        test_seeds=[1343,1344,1345],training_seeds=[2342,2343,2344],matched_training_control="native_control",
        selection="All three validation quality metrics and both warm plaintext speed metrics must improve. Among eligible students minimize validation FID."))
    print("frozen",meta["name"],meta["updates"],meta["checkpoint_sha256"],flush=True)


if __name__=="__main__":
    main()
