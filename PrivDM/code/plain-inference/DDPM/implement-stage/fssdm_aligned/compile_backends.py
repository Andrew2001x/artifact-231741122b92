"""Compile the queued native circuits while GPU training proceeds."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runner
from secure import build
for dataset in ('mnist','cifar10'):
    cfg=runner.setup(dataset)
    print('compiling corrected aligned backend',dataset,flush=True)
    print(build(cfg),flush=True)
