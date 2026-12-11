"""Rebuild unavailable KID reference features from canonical training images only."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import time

import numpy as np

from .cli import config
from .datasets import dataset_root, load_dataset
from .io import read, save, sha


def reference_directory(cfg):
    return Path(cfg.get('base_artifact_dir', cfg['run_dir']))/'metric-reference'


def prepare(cfg):
    # Import metrics first for its existing relocated-Conda CA-path repair.
    from . import metrics  # noqa: F401
    import torch
    from PIL import Image
    from cleanfid import fid, features, resize
    from torchvision.datasets import CIFAR10

    root=reference_directory(cfg);root.mkdir(parents=True,exist_ok=True)
    path=root/'cifar10-train-clean-features.npy';receipt=root/'reference.json'
    batches={}
    source=dataset_root(cfg)
    if (source/'cifar-10-batches-py').is_dir():source=source/'cifar-10-batches-py'
    for name, expected in CIFAR10.train_list:
        item=source/name
        with item.open('rb') as handle:
            digest=hashlib.md5(handle.read()).hexdigest()
        if digest!=expected:raise ValueError('noncanonical CIFAR training batch: '+name)
        batches[name]=dict(md5=digest,sha256=sha(item))
    extractor=Path('/tmp/inception-2015-12-05.pt')
    bindings=dict(training_batches=batches,mode='clean',n=50000,
                  fid_source_sha256=sha(fid.__file__),features_source_sha256=sha(features.__file__),
                  resize_source_sha256=sha(resize.__file__),extractor_sha256=sha(extractor))
    with (root/'reference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            record=read(receipt)
            if record['bindings']!=bindings or record['features_sha256']!=sha(path):
                raise ValueError('frozen KID reference changed')
            result=np.load(path,mmap_mode='r')
            if result.shape!=(50000,2048):raise ValueError('wrong KID reference shape')
            return result,record
        images,_=load_dataset(cfg,'train')
        folder=root/'train-png';folder.mkdir(exist_ok=True)
        for i,image in enumerate(images):
            # Always write exact canonical uint8 pixels, including after an interrupted build.
            Image.fromarray(image).save(folder/f'{i:05d}.png')
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model=fid.build_feature_extractor('clean',device,use_dataparallel=False)
        result=fid.get_folder_features(str(folder),model,num_workers=0,batch_size=64,
                                      device=device,mode='clean',verbose=True,
                                      description='CIFAR-10 training KID reference: ')
        if result.shape!=(50000,2048) or not np.isfinite(result).all():
            raise ValueError('invalid KID training features')
        temp=path.with_name(path.name+'.tmp')
        with temp.open('wb') as handle:np.save(handle,result)
        os.replace(temp,path)
        official_mu,official_cov=features.get_reference_statistics('cifar10',32,mode='clean',split='train')
        actual_mu=result.mean(0);actual_cov=np.cov(result,rowvar=False)
        record=dict(bindings=bindings,features_sha256=sha(path),shape=list(result.shape),
                    origin='locally rebuilt canonical CIFAR-10 train features; not downloaded KID stats',
                    official_test_accessed=False,
                    official_fid_moment_comparison=dict(
                        mean_max_abs=float(np.max(np.abs(actual_mu-official_mu))),
                        covariance_max_abs=float(np.max(np.abs(actual_cov-official_cov))),
                        reference_fid=float(fid.frechet_distance(actual_mu,actual_cov,official_mu,official_cov))))
        save(receipt,record)
        return result,record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--wait-for-budget',action='store_true')
    args=parser.parse_args();cfg=config(args.config)
    if args.wait_for_budget:
        print('Waiting for secure anchor measurements to finish before feature extraction.',flush=True)
        while not (Path(cfg['base_artifact_dir'])/'budget.json').exists():time.sleep(30)
    _,record=prepare(cfg)
    print(record,flush=True)


if __name__=='__main__':main()
