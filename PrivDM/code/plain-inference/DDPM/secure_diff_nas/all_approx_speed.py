"""Paired, warm, synchronized timings with the same compiled five-step driver."""
import argparse
import os
import subprocess
import time
from pathlib import Path
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np

from .all_approx import ROOT, GRID, PREV, cfg_data, checkpoint, indices, initial, network, trajectory
from .io import save, sha
from .model import Backbone, noise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("models",nargs="+",help="native5 or model=checkpoint.npz (model alone uses its initialization)")
    p.add_argument("--exclusive",action="store_true",help="verify this is the only compute process on its GPU at timing boundaries")
    args=p.parse_args()
    checks=[]
    def check_gpu():
        if args.exclusive:
            selected=os.environ["CUDA_VISIBLE_DEVICES"]
            if "," in selected:raise ValueError("exclusive confirmation requires one visible GPU")
            cmd=["nvidia-smi","-i",selected,"--query-compute-apps=pid","--format=csv,noheader,nounits"]
            pids={int(x) for x in subprocess.check_output(cmd,text=True).split() if x.isdecimal()}
            others=len(pids-{os.getpid()})
            if others:raise RuntimeError("another compute process is using the benchmark GPU")
            checks.append(others)
    check_gpu()
    cfg=cfg_data();bb=Backbone(cfg);ids,labels=indices(cfg,"validation")
    requests={}; digests={}
    for item in args.models:
        name,_,path=item.partition("=")
        if name=="native5":
            net=bb.teacher; weights=bb.weights; digests[name]=cfg["release_sha256"]
        else:
            net=network(bb,name)
            weights=checkpoint(path) if path else initial(bb,name,net)
            digests[name]=sha(path) if path else "initialization"
        def build(net):
            run=trajectory(net,bb.alpha,GRID,PREV)
            @jax.jit
            def sample(params,ii,yy):
                result,_=run(params,noise(343,ii),yy)
                return jnp.clip((result[:,:,:,0]+1)*.5,0,1)
            return sample
        requests[name]=(build(net),jax.device_put(weights))
    runs=[]
    for batch,reps in ((1,12),(32,3)):
        for fn,params in requests.values():
            for _ in range(3): np.asarray(fn(params,ids[:batch],labels[:batch]))
        names=list(requests)
        for rep in range(reps):
            check_gpu()
            k=rep%len(names)
            for name in names[k:]+names[:k]:
                fn,params=requests[name]
                ii=ids[rep:rep+1] if batch==1 else ids
                yy=labels[rep:rep+1] if batch==1 else labels
                start=time.monotonic()
                for i in range(0,len(ii),batch):
                    x=ii[i:i+batch];y=yy[i:i+batch]
                    if len(x)<batch:
                        y=np.pad(y,(0,batch-len(y)),mode="edge")
                        x=np.pad(x,(0,batch-len(x)),mode="edge")
                    np.asarray(fn(params,x,y))
                elapsed=time.monotonic()-start
                runs.append(dict(name=name,batch=batch,rep=rep,n=len(ii),elapsed_s=elapsed))
            check_gpu()
    summary={}
    for name in requests:
        get=lambda b:[r["elapsed_s"] for r in runs if r["name"]==name and r["batch"]==b]
        summary[name]=dict(single_ms=median(get(1))*1000,batch32_images_s=len(ids)/median(get(32)))
    save(args.out,dict(gpu=jax.devices()[0].device_kind,jax=jax.__version__,digests=digests,
         seed=343,summary=summary,runs=runs,other_gpu_processes_at_boundaries=checks))
    print(summary,flush=True)


if __name__=="__main__":
    main()
