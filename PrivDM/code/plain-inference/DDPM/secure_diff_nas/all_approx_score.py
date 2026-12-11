"""Score generated arrays using the frozen project evaluator and original split IDs."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from .cli import config
from .datasets import dataset_spec, generation_plan, load_dataset
from .io import read, save, sha
from .metrics import Extractors, score_file, verify_test_access


def score(cfg, extractor, path, split):
    verify_test_access(cfg,split)
    with np.load(path) as pack:
        images=pack["images"];ids=pack["reference_indices"];labels=pack["labels"]
        spec=dataset_spec(cfg)
        _,official=load_dataset(cfg,"test" if split=="test" else "train")
        if split=="test":
            expected=np.arange(len(official),dtype=np.int32)
        else:
            with np.load(Path(cfg["run_dir"])/"split_indices.npz") as s: expected=s[split]
        np.testing.assert_array_equal(ids,expected)
        if "generation_ids" in pack:
            expected_count=int(cfg["final_n"]) if split=="test" else len(expected)
            if len(images)!=expected_count: raise ValueError(f"expected {expected_count} generated images, got {len(images)}")
            plan=generation_plan(cfg,split,expected,count=expected_count)
            np.testing.assert_array_equal(pack["generation_ids"],plan["generation_ids"])
            np.testing.assert_array_equal(labels,plan["labels"])
        else:
            np.testing.assert_array_equal(labels,official[ids])
        shape=(len(labels),spec.image_size,spec.image_size) if spec.channels==1 else (len(labels),*spec.image_shape)
        assert np.isfinite(images).all() and images.dtype==np.float32 and images.shape==shape
        assert images.min()>=0 and images.max()<=1
    result=score_file(cfg,path,split,features=extractor)
    with torch.inference_mode():
        parts=[]
        from .metrics import torch_images
        for batch in torch_images(images).split(32):
            parts.append(extractor.classifier(batch.to(extractor.device)*2-1).argmax(1).cpu().numpy())
        pred=np.concatenate(parts)
    correct=(pred==labels)
    if result["class_acc"]!=float(correct.mean()):
        raise ValueError("independent classification count differs")
    save(path.with_suffix(".classes.json"),dict(correct=int(correct.sum()),total=len(labels),real_references=len(ids),
         correct_by_class=np.bincount(labels,weights=correct,minlength=10).astype(int).tolist(),
         count_by_class=np.bincount(labels,minlength=10).tolist(),npz_sha256=sha(path)))
    print(path,round(result["fid_std"],4),round(result["kid"],6),round(result["class_acc"],5),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("pilot","validation","test"));p.add_argument("files",nargs="+",type=Path)
    p.add_argument("--wait",action="store_true")
    a=p.parse_args();cfg=config(Path(os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml")));extractor=Extractors(cfg)
    todo=list(a.files)
    while todo:
        for path in list(todo):
            if not path.is_file():
                if a.wait:continue
                raise FileNotFoundError(path)
            marker=path.with_suffix(".classes.json")
            if not marker.exists() or not path.with_suffix(".metrics.json").exists() or read(marker)["npz_sha256"]!=sha(path):
                score(cfg,extractor,path,a.split)
            todo.remove(path)
        if todo:time.sleep(8)
