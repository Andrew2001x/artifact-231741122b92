"""Shared final-evaluation guard used by generation, Q24 scoring and reports."""
from pathlib import Path
from .io import read,sha


def validate_manifest(path):
    path=Path(path);gate=read(path)
    if not gate.get('artifacts'):raise ValueError('frozen artifact bindings missing')
    for name,digest in gate['artifacts'].items():
        if sha(name)!=digest:raise ValueError('frozen CIFAR artifact changed: '+name)
    root=path.parent
    for key,digest in gate['checkpoints'].items():
        meta=read(root/key/'complete.json')
        if sha(meta['checkpoint'])!=digest or meta['checkpoint_sha256']!=digest:
            raise ValueError('frozen checkpoint changed: '+key)
    return gate
