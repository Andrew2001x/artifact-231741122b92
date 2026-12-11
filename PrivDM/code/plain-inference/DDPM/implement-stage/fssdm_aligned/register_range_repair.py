"""Append provenance for the observed first-update numerical failure."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'implement-stage/fssdm_aligned'
BASE=ROOT/'results/fssdm_aligned_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

for dataset in ('mnist','cifar10'):
    out=BASE/dataset;folder=out/'official-3342'
    if any(folder.glob('*.msgpack')) or any(folder.glob('*.npz')):
        raise ValueError('cannot revise numerical circuit after optimizer updates were saved')
    old=out/'protocol-before-range-repair.json'
    if not old.exists():shutil.copy2(out/'protocol.json',old)
    failed=out/'pipeline/train-before-range-repair.log'
    if not failed.exists():shutil.copy2(out/'pipeline/train.log',failed)
    protocol=json.loads(old.read_text())
    paths=list(protocol['source_and_inputs'])+[str(SOURCE/'secure.py'),str(Path(__file__).resolve())]
    protocol['source_and_inputs']={name:sha(name) for name in paths}
    protocol['reciprocal_range_repair']=dict(
        reason='Both original first real updates failed before any optimizer checkpoint; attention polynomial denominator exceeded row width (observed MNIST 178301 vs 196).',
        normalization_iterations=38,public_upper=2**39,constant_factor_precision='Q24 dyadic factor with zero after exhaustion',
        previous_protocol_sha256=sha(old),failed_actual_training_log_sha256=sha(failed),
        prior_updates_completed=0,registered=datetime.datetime.now().astimezone().isoformat(),
        baseline_scope='corrected FSSDM-aligned circuit, not the verbatim original executable; new protocol costs must be measured')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(dataset,'registered corrected public reciprocal range',flush=True)
