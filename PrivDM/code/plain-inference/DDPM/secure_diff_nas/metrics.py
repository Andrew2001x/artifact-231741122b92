"""Image metrics in an independent torch environment. All feature paths are explicit."""

import argparse
import ast
import os
import importlib.util
from pathlib import Path
import ssl

# Relocated Conda environments can retain an unavailable build-prefix CA path.
# Use the host trust store when the environment has no usable default CA file.
_system_ca=Path('/etc/ssl/certs/ca-certificates.crt')
if ssl.get_default_verify_paths().cafile is None and _system_ca.is_file():
    os.environ.setdefault('SSL_CERT_FILE',str(_system_ca))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor

from .datasets import dataset_spec, load_dataset, stratified_splits
from .io import read, save, sha

FID_FEATURE_BATCH=32


def classes():
    from torchvision.models import inception_v3
    path=Path("upstream/FSSDM/code/plain-inference/DDPM/plain.py")
    names={"MNISTCnnClassifier","InceptionV3Feature"}
    tree=ast.parse(path.read_text(encoding="utf-8"))
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    ns=dict(torch=torch,nn=nn,F=F,Tensor=Tensor,inception_v3=inception_v3)
    exec(compile(tree,str(path),"exec"),ns)
    return ns


def torch_images(images):
    array=np.array(images,copy=True)
    if array.ndim==3: array=array[...,None]
    if array.ndim!=4 or array.shape[-1] not in (1,3):
        raise ValueError(f"expected NHWC grayscale/RGB images, got {array.shape}")
    tensor=torch.from_numpy(array.transpose(0,3,1,2)).float()
    return tensor/255. if array.dtype==np.uint8 else tensor


class _BasicBlock(nn.Module):
    expansion=1
    def __init__(self,source,width,stride=1):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(source,width,3,stride=stride,padding=1,bias=False),
                                nn.BatchNorm2d(width),nn.ReLU(inplace=True),
                                nn.Conv2d(width,width,3,padding=1,bias=False),nn.BatchNorm2d(width))
        self.skip=(nn.Identity() if stride==1 and source==width else
                   nn.Sequential(nn.Conv2d(source,width,1,stride=stride,bias=False),nn.BatchNorm2d(width)))

    def forward(self,x):
        return F.relu(self.body(x)+self.skip(x),inplace=True)


class Cifar10Classifier(nn.Module):
    """CIFAR-style ResNet-18 used only for independent conditional accuracy."""
    def __init__(self,num_classes=10):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        blocks=[];source=64
        for stage,width in enumerate((64,128,256,512)):
            for index in range(2):
                stride=2 if stage and index==0 else 1
                blocks.append(_BasicBlock(source,width,stride));source=width
        self.blocks=nn.Sequential(*blocks)
        self.head=nn.Linear(512,num_classes)

    def forward(self,x):
        return self.head(self.blocks(self.stem(x)).mean((2,3)))


def train_classifier(cfg):
    root=Path(cfg["run_dir"])
    root.mkdir(parents=True,exist_ok=True)
    spec=dataset_spec(cfg)
    imgs,labels=load_dataset(cfg,"train")
    partition=stratified_splits(labels,cfg)
    rng=np.random.default_rng(10042)
    ids=rng.permutation(partition["classifier_train"])
    if spec.name=="cifar10":
        train,val=ids,partition["pilot"]
    else:
        holdout=min(int(cfg.get("classifier_holdout",2000)),len(ids)//5)
        val,train=ids[:holdout],ids[holdout:]
    torch.manual_seed(10042)
    torch.cuda.manual_seed_all(10042)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net=(Cifar10Classifier(spec.num_classes) if spec.name=="cifar10" else classes()["MNISTCnnClassifier"]()).to(device)
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    x=torch_images(imgs)
    y=torch.as_tensor(labels.copy(),dtype=torch.long)
    logs=[]
    best_accuracy=-1.;best_state=None;best_epoch=None
    epochs=int(cfg.get("classifier_epochs",100 if spec.name=="cifar10" else 5))
    for epoch in range(epochs):
        net.train()
        for block in np.array_split(rng.permutation(train),int(np.ceil(len(train)/128))):
            u=x[block].to(device)*2-1
            target=y[block].to(device)
            if spec.name=="cifar10":
                padded=F.pad(u,(4,4,4,4),mode="reflect")
                top=rng.integers(0,9,size=len(block));left=rng.integers(0,9,size=len(block))
                u=torch.stack([padded[i,:,top[i]:top[i]+32,left[i]:left[i]+32] for i in range(len(block))])
                flip=torch.as_tensor(rng.random(len(block))<.5,device=device)
                u[flip]=u[flip].flip(-1)
            loss=F.cross_entropy(net(u),target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            correct=[]
            for ix in np.array_split(val,max(1,int(np.ceil(len(val)/256)))):
                correct.append(net(x[ix].to(device)*2-1).argmax(1).cpu()==y[ix])
            acc=float(torch.cat(correct).float().mean())
        logs.append({"epoch":epoch+1,"holdout_acc":acc})
        print('classifier',epoch+1,'/',epochs,'holdout_acc',acc,flush=True)
        if acc>best_accuracy:
            best_accuracy=acc;best_epoch=epoch+1
            best_state={name:value.detach().cpu().clone() for name,value in net.state_dict().items()}
    out=root/"classifier.pt"
    torch.save(best_state if spec.name=='cifar10' else net.cpu().state_dict(),out)
    np.savez_compressed(root/"classifier_indices.npz",train=train,holdout=val)
    source=("independent CIFAR-style ResNet-18 classifier" if spec.name=="cifar10" else
            "FSSDM public MNISTCnnClassifier architecture, independently trained")
    save(root/"classifier.json",{"source":source,"dataset":spec.name,
         "train":len(train),"holdout":len(val),"epochs":logs,"selected_epoch":best_epoch,
         "official_test_accuracy":None,"sha256":sha(out)})
    print(logs,flush=True)


def canonical_inception(asset_dir):
    base=Path(asset_dir)
    file=base/"pt_inception-2015-12-05-6726825d.pth"
    if not sha(file).startswith("6726825d"): raise ValueError("FID weights digest mismatch")
    module_spec=importlib.util.spec_from_file_location("fid_inception",base/"inception.py")
    module=importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.load_state_dict_from_url=lambda *a,**kw:torch.load(file,map_location="cpu",weights_only=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return module.InceptionV3().to(device).eval().requires_grad_(False)


class Extractors:
    def __init__(self,cfg,source=False):
        self.cfg=cfg
        self.spec=dataset_spec(cfg)
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if source and self.spec.name!="mnist": raise ValueError("FSSDM source metrics are MNIST-specific")
        self.canonical=canonical_inception(cfg["asset_dir"])
        cls=classes() if self.spec.name=="mnist" else None
        self.source=cls["InceptionV3Feature"]().to(self.device).eval() if source else None
        self.classifier=(Cifar10Classifier(self.spec.num_classes) if self.spec.name=="cifar10" else
                         cls["MNISTCnnClassifier"]()).to(self.device).eval()
        self.classifier.load_state_dict(torch.load(Path(cfg["run_dir"])/"classifier.pt",map_location="cpu",weights_only=True))

    @torch.inference_mode()
    def features(self,images):
        # images are exact sampler float32 values, already mapped to [0,1].
        x=torch_images(np.asarray(images,dtype=np.float32))
        parts,src,classes_pred=[],[],[]
        for batch in x.split(FID_FEATURE_BATCH):
            u=batch.to(self.device)
            rgb=u.repeat(1,3,1,1) if u.shape[1]==1 else u
            parts.append(self.canonical(rgb)[0].flatten(1).cpu().numpy())
            classes_pred.append(self.classifier(u*2-1).argmax(1).cpu().numpy())
            if self.source is not None: src.append(self.source(u).cpu().numpy())
        return np.concatenate(parts),np.concatenate(classes_pred),np.concatenate(src) if src else None


def frechet(x,y):
    # Trace of the geometric covariance term equals the nuclear norm of X Y^T.
    # For larger n the symmetric 2048-dimensional covariance calculation is cheaper.
    x,y=x.astype(np.float64),y.astype(np.float64)
    mean_delta=y.mean(0)-x.mean(0)
    mean=float(np.sum(mean_delta**2))
    x=(x-x.mean(0))/np.sqrt(len(x)-1)
    y=(y-y.mean(0))/np.sqrt(len(y)-1)
    if max(len(x),len(y))<=x.shape[1]:
        tr=float(np.linalg.svd(x@y.T,compute_uv=False).sum())
    else:
        d,v=np.linalg.eigh(x.T@x)
        root=(v*np.sqrt(np.maximum(d,0)))@v.T
        m=root@(y.T@y)@root
        tr=float(np.sum(np.sqrt(np.maximum(np.linalg.eigvalsh((m+m.T)*.5),0))))
    return float(mean+np.sum(x*x)+np.sum(y*y)-2*tr)


def source_fid(x,y):
    path=Path("upstream/FSSDM/code/plain-inference/DDPM/plain.py")
    tree=ast.parse(path.read_text(encoding="utf-8"))
    names={"compute_activation_statistics","_sqrt_matrix_product","compute_fid"}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    ns=dict(torch=torch,Tensor=Tensor)
    exec(compile(tree,str(path),"exec"),ns)
    a,aa=ns["compute_activation_statistics"](torch.from_numpy(x))
    b,bb=ns["compute_activation_statistics"](torch.from_numpy(y))
    return ns["compute_fid"](a,aa,b,bb)


def source_metrics(real_images,generated,real_features,fake_features,seed):
    from typing import Tuple
    base=Path("upstream/FSSDM/code/plain-inference/DDPM")
    ns=dict(torch=torch,np=np,F=F,Tensor=Tensor,Tuple=Tuple)
    for file,names in (
        ("plain_kid_jax.py",{"_polynomial_kernel","_kid_mmd2_unbiased","compute_kid_from_features"}),
        ("ssim_common.py",{"build_gaussian_window","filter_with_window","ssim_per_image","calculate_ssim_score"})):
        path=base/file
        tree=ast.parse(path.read_text(encoding="utf-8"))
        tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        exec(compile(tree,str(path),"exec"),ns)
    k,sd=ns["compute_kid_from_features"](torch.from_numpy(real_features),torch.from_numpy(fake_features),1000,50,int(seed))
    a=real_images[:,None].astype(np.float32)/255.
    b=generated[:,None].astype(np.float32)
    quant=np.rint(b*255).clip(0,255)/255.
    sm,_=ns["calculate_ssim_score"](a,quant,torch.device("cuda"),64,11,1.5)
    return {"kid_source":k,"kid_source_subset_sd":sd,"source_ssim_real_order":sm,
            "source_mse_real_order":float(np.mean((a-b)**2))}


def kid(x,y,seed=817):
    n=min(1000,len(x),len(y))
    if n<2: raise ValueError("KID needs at least two features per population")
    rng=np.random.default_rng(seed)
    values=[]
    # Repeating a full-size subset yields the same U statistic.
    for _ in range(1 if n==len(x)==len(y) else 20):
        a=x[rng.choice(len(x),n,replace=False)].astype(np.float64)
        b=y[rng.choice(len(y),n,replace=False)].astype(np.float64)
        k=lambda u,v:(1+u@v.T/u.shape[1])**3
        aa,bb=k(a,a),k(b,b)
        values.append((aa.sum()-aa.trace()+bb.sum()-bb.trace())/(n*(n-1))-2*k(a,b).mean())
    return float(np.mean(values))


def score_file(cfg,src,split,source=False,features=None):
    root=Path(cfg["run_dir"])
    verify_test_access(cfg,split)
    pack=np.load(src)
    if split=="test" and "generation_ids" in pack and len(pack["images"])!=int(cfg["final_n"]):
        raise ValueError(f"test archive contains {len(pack['images'])} generated images; expected {cfg['final_n']}")
    indices=pack["reference_indices"]
    if features is None: features=Extractors(cfg,source=source)
    cache=root/"feature_cache"
    cache.mkdir(exist_ok=True)
    import hashlib
    key=hashlib.sha256(indices.tobytes()).hexdigest()[:16]
    name=cache/f"{split}_{key}_{int(source)}.npz"
    if not name.exists():
        real,labels=load_dataset(cfg,"test" if split=="test" else "train")
        ref,guess,sref=features.features(real[indices].astype(np.float32)/255.)
        np.savez(name,canonical=ref,accuracy=np.mean(guess==labels[indices]),**({"source":sref} if source else {}))
    with np.load(name) as real:
        fake,pred,sfake=features.features(pack["images"])
        scores={"n":len(fake),"fid_std":frechet(real["canonical"],fake),"kid":kid(real["canonical"],fake),
                "class_acc":float(np.mean(pred==pack["labels"])), "real_classifier_accuracy":float(real["accuracy"]),
                "fid_source":source_fid(real["source"],sfake) if source else None}
        if source:
            imgs,_=load_dataset(cfg,"test" if split=="test" else "train")
            mono=imgs[indices,...,0] if imgs.shape[-1]==1 else imgs[indices]
            scores.update(source_metrics(mono,pack["images"],real["source"],sfake,int(pack["seed"])))
    save(Path(src).with_suffix(".metrics.json"),scores)
    return scores


def verify_test_access(cfg,split):
    if split!="test": return
    root=Path(cfg["run_dir"])
    if read(root/"test_access.json")["manifest_sha256"]!=sha(root/"frozen_manifest.json"):
        raise ValueError("test scores require frozen, verified candidates")


if __name__=="__main__":
    import yaml
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["classifier","score","batch"])
    parser.add_argument("--config",default=os.environ.get("FDM_CONFIG","secure_diff_nas/configs/mnist_search.yaml"))
    parser.add_argument("--images")
    parser.add_argument("--split",default="validation")
    parser.add_argument("--source",action="store_true")
    a=parser.parse_args()
    from .cli import config
    cfg=config(Path(a.config))
    if a.action=="classifier": train_classifier(cfg)
    elif a.action=="batch":
        import glob
        ext=Extractors(cfg,a.source)
        for name in sorted(glob.glob(a.images)):
            marker=Path(name).with_suffix(".metrics.json")
            if not marker.exists(): print(name,score_file(cfg,name,a.split,a.source,ext),flush=True)
    else: print(score_file(cfg,a.images,a.split,a.source))
