"""Run a single component of the experiment using the orchestration config."""
import argparse
import os
from pathlib import Path

from .cli import config
from .io import read


def main():
    from . import architecture,final,layer,selection
    parser=argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--config",type=Path,default=Path(os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml")))
    a=parser.parse_args();cfg=config(a.config)
    common={"p3-validate":selection.validate_global,"p3-freeze":selection.freeze_global,
            "p4-search":layer.search,"p4-validate":layer.validate,"p4-freeze":layer.freeze,
            "p5-enumerate":architecture.enumerate_candidates,"p5-freeze":architecture.freeze,
            "ablation-plan":final.ablation_plan,"freeze-final":final.freeze,"get-test":final.acquire_test,
            "sweep":final.sweep}
    if a.action=="p5-train": architecture.train(cfg,a.index)
    elif a.action=="ablation-train":
        jobs=read(Path(cfg["run_dir"])/"arch_ablation"/"plan.json")
        if a.index<len(jobs) and not jobs[a.index]["reuses_trained_main"]: architecture.train(cfg,0,jobs[a.index])
    elif a.action=="generate-final": final.generate(cfg,a.index,a.workers)
    elif a.action in common: common[a.action](cfg)
    else: parser.error("unknown phase "+a.action)


if __name__=="__main__": main()
