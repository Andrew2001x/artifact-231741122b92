"""Train the original-function CIFAR-10 teacher from scratch."""

import argparse
import os
from pathlib import Path

from .cli import config
from .datasets import dataset_spec
from .io import sha,read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("secure_diff_nas/configs/cifar10_search.yaml"))
    parser.add_argument("--seed",type=int,default=3341)
    parser.add_argument("--steps",type=int)
    parser.add_argument("--micro",type=int,default=16)
    args=parser.parse_args()
    cfg=config(args.config)
    if dataset_spec(cfg).name!="cifar10": raise ValueError("cifar10_train requires dataset: cifar10")
    steps=int(args.steps or cfg['train_steps'])
    fixed=int(cfg.get('teacher_freeze_step',cfg['teacher_step']))
    if steps!=fixed:raise ValueError(f'teacher budget is fixed at {fixed}; automatic extensions are disabled')
    existing=Path(cfg['run_dir'])/'teacher'/f'ema-{fixed}.npz'
    if existing.exists():
        meta=read(existing.with_suffix('.json'))
        if meta['updates']!=fixed or meta['checkpoint_sha256']!=sha(existing):raise ValueError('fixed teacher checkpoint is corrupt')
        print('reusing immutable fixed teacher checkpoint:',existing,flush=True)
        return
    split=Path(cfg.get('split_indices',Path(cfg["run_dir"])/"split_indices.npz"))
    if not split.is_file():
        raise FileNotFoundError(f"prepare the dataset first: python -m secure_diff_nas.cifar10_test data --config {args.config}")
    os.environ["FDM_CONFIG"]=str(args.config.resolve())
    from .fair_ddpm_train import train_model
    folder=Path(cfg["run_dir"])/"teacher"
    train_model("native",args.seed,folder,steps=steps,micro=args.micro,lr=2e-4)
    checkpoint=folder/"weights.npz"
    print(f"teacher checkpoint: {checkpoint}")
    print(f"release_sha256: {sha(checkpoint)}")


if __name__=="__main__":
    main()
