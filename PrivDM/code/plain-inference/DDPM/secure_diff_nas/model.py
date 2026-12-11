"""Instrument the checkpoint-compatible public Flax source without changing its modules."""

import hashlib
import importlib
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict

from .datasets import dataset_spec, model_parameters
from .diffusion_schedule import load as load_diffusion_schedule
from .io import sha
from .operators import Arithmetic, EXP, NORM, RECIP, SILU


def stage(path):
    stem=path.strip("/").split("/")[0]
    if stem.startswith("downs_"): return "encoder"
    if stem.startswith("mid_"): return "middle"
    if stem.startswith("ups_"): return "decoder"
    return "boundary"


STAGES=("encoder","middle","decoder","boundary")


class Routes:
    def __init__(self,specs,policy,capture=False,drop=(),dynamic=False,site_slots=None,exp_choices=EXP):
        self.specs=specs
        self.policy=policy
        self.capture=capture
        self.drop=frozenset(drop)
        self.events={}
        self.ops=Arithmetic(jnp)
        self.dynamic=dynamic
        self.codes=None
        self.site_slots=site_slots
        self.exp_choices=exp_choices

    def code(self,module,col,label=None):
        if self.site_slots is not None:
            path=(module.scope.path_text.rstrip("/")+"/"+label).lstrip("/")
            return self.codes[self.site_slots[path,col]]
        return self.codes[STAGES.index(stage(module.scope.path_text)),col]

    def norm_gain(self,module,variance):
        return jax.lax.switch(self.code(module,3,"groupnorm"),
                              [lambda x,k=k:self.ops.table(x,self.specs[k]) for k in NORM],variance)

    def observe(self,module,label,x,kind,rows=None):
        path=(module.scope.path_text.rstrip("/")+"/"+label).lstrip("/")
        shape=tuple(map(int,x.shape))
        self.events[path]=dict(family=kind,shape=shape,stage=stage(path))
        if self.capture:
            if rows is None:
                flat=x.reshape(-1)
                v=flat[::max(1,flat.size//64)][:64]
            else:
                flat=x.reshape(-1,rows)
                v=flat[::max(1,flat.shape[0]//4)][:4]
            module.sow("profile",label,v)
        return self.policy.get(path,self.policy.get(stage(path),self.policy.get("*",{})))

    def silu(self,module,x,label):
        choice=self.observe(module,label,x,"silu").get("silu")
        if self.dynamic:
            return jax.lax.switch(self.code(module,0,label),
                                  [lambda u,k=k:self.ops.scalar(u,self.specs[k]) for k in SILU],x)
        return nn.silu(x) if choice is None else self.ops.scalar(x,self.specs[choice])

    def attention(self,module,x):
        policy=self.observe(module,"softmax",x,"softmax",x.shape[-1])
        if self.dynamic:
            u=x-jnp.max(x,axis=-1,keepdims=True)
            e=jax.lax.switch(self.code(module,1,"softmax"),[lambda z,k=k:self.ops.scalar(z,self.specs[k]) for k in self.exp_choices],u)
            d=jnp.sum(e,axis=-1,keepdims=True)
            b=x.shape[-1]
            def normalize(k):
                g=self.ops.table(d,self.specs[f"{k}_{b}"])
                y=e*g
                return y+jnp.maximum(1-d*g,0)/b if k=="r_residual" else y
            return jax.lax.switch(self.code(module,2,"softmax"),[lambda k=k:normalize(k) for k in RECIP])
        if "exp" not in policy and "recip" not in policy: return nn.softmax(x,axis=-1)
        if "exp" in policy and "recip" in policy:
            return self.ops.softmax(x,self.specs,policy["exp"],policy["recip"])
        # Single-component replacements are explicitly diagnostic.
        z=x-jnp.max(x,axis=-1,keepdims=True)
        e=jnp.exp(z) if "exp" not in policy else self.ops.scalar(z,self.specs[policy["exp"]])
        d=e.sum(axis=-1,keepdims=True)
        if "recip" not in policy: return e/d
        r=policy["recip"]
        g=self.ops.table(d,self.specs[f"{r}_{x.shape[-1]}"])
        out=e*g
        return out+jnp.maximum(1-d*g,0)/x.shape[-1] if r=="r_residual" else out


def instrument(root,routes):
    """Replace only explicit evaluation sites, validating each source match."""
    root=Path(root).resolve()
    src=(root/"flax_ddpm"/"unet.py").read_text(encoding="utf-8")
    def one(a,b):
        nonlocal src
        if src.count(a)!=1: raise RuntimeError("unexpected upstream source at "+a)
        src=src.replace(a,b)
    def one_of(options):
        matches=[(a,b) for a,b in options if src.count(a)==1]
        if len(matches)!=1: raise RuntimeError("unexpected upstream source variants: "+str([a for a,_ in options]))
        one(*matches[0])
    one_of((("return nn.GroupNorm(num_groups=num_groups)","return GroupNorm(num_groups=num_groups)"),
            ("return nn.GroupNorm(num_groups=num_groups, epsilon=1e-5)",
             "return GroupNorm(num_groups=num_groups, epsilon=1e-5)")))
    one("attention = nn.softmax(dot_products, axis=-1)","attention = routes.attention(self,dot_products)")
    one("out = activation_fn(norm_1(x))","out = routes.silu(self,norm_1(x),'act_in')")
    one("time_bias(activation_fn(time_emb))","time_bias(routes.silu(self,time_emb,'act_time'))")
    one("activation_fn(norm_2(out))","routes.silu(self,norm_2(out),'act_out')")
    one("                nn.silu,","                lambda x: routes.silu(self,x,'act_time_mlp'),")
    one_of((("self.activation(self.out_norm(x))","routes.silu(self,self.out_norm(x),'act_final')"),
            ("x = self.activation(normalized)","x = routes.silu(self,normalized,'act_final')")))
    one_of((("if self.use_attention else lambda x: x",
             "if self.use_attention and self.scope.path_text.strip('/') not in routes.drop else lambda x: x"),
            ("if self.use_attention:\n            out = AttentionBlock(self.out_channels, self.norm, self.num_groups)(out, deterministic)",
             "if self.use_attention and self.scope.path_text.strip('/') not in routes.drop:\n            out = AttentionBlock(self.out_channels, self.norm, self.num_groups)(out, deterministic)")))
    class GroupNorm(nn.GroupNorm):
        @nn.compact
        def __call__(self,x):
            channels=x.shape[-1]
            vals=x.reshape(*x.shape[:-1],self.num_groups,channels//self.num_groups)
            axes=(1,2,4)
            shape=(1,1,1,self.num_groups,channels//self.num_groups)
            policy=routes.observe(self,"groupnorm",x,"groupnorm")
            mean=jnp.mean(vals,axis=axes,keepdims=True)
            if routes.capture:
                v=jnp.mean((vals-mean)**2,axis=axes)
                self.sow("profile","variance",v.reshape(-1)[:64])
            if "norm" not in policy and not routes.dynamic:
                return super().__call__(x)
            gain=self.param("scale",nn.initializers.ones,(channels,))
            bias=self.param("bias",nn.initializers.zeros,(channels,))
            n=x.shape[1]*x.shape[2]*channels//self.num_groups
            # Common statistics and affine are outside the public gain switch.
            if routes.dynamic:
                centered=vals-mean
                var=jnp.mean(centered**2,axis=axes,keepdims=True)+self.epsilon
                inv=routes.norm_gain(self,var)
                out=centered*inv*gain.reshape(shape)+bias.reshape(shape)
            else:
                out=routes.ops.norm(vals,routes.specs[policy["norm"]],axes,n,self.epsilon,gain.reshape(shape),bias.reshape(shape))
            return out.reshape(x.shape)
    ns={"__name__":__name__,"GroupNorm":GroupNorm,"routes":routes}
    exec(compile(src,str(root/"flax_ddpm"/"unet.py"),"exec"),ns)
    return ns["UNet"]


class Backbone:
    def __init__(self,cfg,require_checkpoint=True):
        root=Path(cfg["source_root"]).resolve()
        sys.path.insert(0,str(root))
        self.root=root
        self.original=importlib.import_module("flax_ddpm.unet").UNet
        loaded=Path(sys.modules[self.original.__module__].__file__).resolve()
        if loaded != (root/'flax_ddpm'/'unet.py').resolve():
            raise RuntimeError(f'wrong U-Net source already imported: {loaded}; expected {root}')
        self.spec=dataset_spec(cfg)
        if self.spec.name == "cifar10":
            manifest=load_diffusion_schedule(cfg)
            self.alpha=np.asarray(manifest["alpha_bar"],dtype=np.float32)
            self.schedule_sha256=manifest["schedule_sha256"]
        else:
            diffusion=importlib.import_module("flax_ddpm.diffusion")
            self.alpha=np.cumprod(1-np.asarray(diffusion.generate_cosine_schedule(1000),dtype=np.float64)).astype(np.float32)
            self.schedule_sha256=None
        self.image_shape=self.spec.image_shape
        self.args={**model_parameters(cfg),"activation":nn.silu}
        self.teacher=self.original(**self.args)
        label=min(8,self.spec.num_classes-1)
        v=jax.eval_shape(lambda:self.teacher.init(jax.random.PRNGKey(0),jnp.zeros((1,*self.image_shape)),jnp.array([501]),jnp.array([label])))
        expected=flatten_dict(v["params"])
        name=Path(cfg.get("teacher_checkpoint",Path(cfg["asset_dir"])/"teacher.msgpack"))
        digest=str(cfg.get("release_sha256",""))
        self.weights=None;self.step=0;actual=expected
        if require_checkpoint:
            if len(digest)!=64:
                raise ValueError("release_sha256 must be replaced with the 64-character digest of the trained checkpoint")
            if not name.is_file():
                raise FileNotFoundError(f"dataset-specific teacher checkpoint not found: {name}")
            if sha(name)!=digest: raise ValueError("unexpected checkpoint digest")
            if name.suffix==".npz":
                with np.load(name) as saved:
                    self.weights=unflatten_dict({tuple(k.split("/")):saved[k] for k in saved.files})
                meta=name.with_suffix('.json') if name.with_suffix('.json').is_file() else name.parent/"done.json"
                if meta.is_file():
                    import json
                    record=json.loads(meta.read_text(encoding="utf-8"))
                    if record.get("checkpoint_sha256")!=digest: raise ValueError("teacher metadata digest differs")
                    self.step=int(record["updates"])
                else:
                    self.step=int(cfg.get("teacher_step",cfg.get("train_steps",0)))
            else:
                with name.open("rb") as f: saved=pickle.load(f)
                self.weights=saved["ema_params"]["model"]
                self.step=int(saved["step"])
            actual=flatten_dict(self.weights)
            if actual.keys()!=expected.keys() or any(actual[k].shape!=t.shape for k,t in expected.items()):
                raise ValueError("release parameter paths/shapes differ from the configured U-Net")
        self.summary={"checkpoint_step":self.step,"parameter_leaves":len(actual),
                      "parameter_elements":sum(v.size for v in actual.values()),
                      "residual_blocks":sum(k[-2]=="Dense_0" and k[-1]=="kernel" for k in actual),
                      "attention_blocks":sum(k[-2]=="to_qkv" and k[-1]=="kernel" for k in actual),
                      "checkpoint_sha256":digest if require_checkpoint else None,
                      "dataset":self.spec.name,"image_shape":list(self.image_shape),
                      "diffusion_schedule_sha256":self.schedule_sha256,
                      "unet_source_sha256":sha(root/"flax_ddpm"/"unet.py")}

    def model(self,routes,overrides=None):
        return instrument(self.root,routes)(**{**self.args,**(overrides or {})})


def schedule(steps):
    if not 1<steps<1000 or 1000%steps: raise ValueError("source uniform step list requires an interior divisor of 1000")
    ts=np.arange(0,1000,1000//steps,dtype=np.int32)+1
    return ts[::-1].copy(),np.r_[0,ts[:-1]][::-1].astype(np.int32)


def noise(seed,ids,shape=(28,28,1)):
    # Follow the project requirement that batch grouping cannot change a sample.
    base=jax.random.PRNGKey(seed)
    shape=tuple(map(int,shape))
    if len(shape)!=3 or any(v<=0 for v in shape): raise ValueError(f"invalid image shape {shape}")
    return jax.vmap(lambda i:jax.random.normal(jax.random.fold_in(base,i),shape))(jnp.asarray(ids,dtype=jnp.uint32))
