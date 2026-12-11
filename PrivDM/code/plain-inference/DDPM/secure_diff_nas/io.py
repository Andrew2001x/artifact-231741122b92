import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else _hash(f)


def _hash(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()


def save(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",encoding="utf-8")
    os.replace(tmp,path)


def table(path,rows):
    if not rows: raise ValueError(f"empty result table {path}")
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp,path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mnist(root, split="train"):
    base="train" if split=="train" else "t10k"
    def unpack(kind,ndim):
        with gzip.open(Path(root)/f"{base}-{kind}-idx{ndim}-ubyte.gz","rb") as f:
            magic,=struct.unpack(">I",f.read(4))
            if magic!=2048+ndim: raise ValueError("incorrect IDX format")
            shape=struct.unpack(">"+"I"*ndim,f.read(4*ndim))
            return np.frombuffer(f.read(),np.uint8).reshape(shape)
    images,labels=unpack("images",3),unpack("labels",1)
    if len(images)!=len(labels) or images.shape[1:]!=(28,28): raise ValueError("incorrect MNIST shape")
    return images,labels


def splits(labels,cfg):
    rng=np.random.default_rng(cfg["seed"])
    groups=[rng.permutation(np.flatnonzero(labels==c)).tolist() for c in range(10)]
    result={}
    for name in ("calibration","pilot","validation"):
        indices=[groups[i%10].pop() for i in range(cfg[name])]
        result[name]=np.array(indices,dtype=np.int32)
    result["classifier_train"]=np.asarray(sorted(v for group in groups for v in group),dtype=np.int32)
    return result
