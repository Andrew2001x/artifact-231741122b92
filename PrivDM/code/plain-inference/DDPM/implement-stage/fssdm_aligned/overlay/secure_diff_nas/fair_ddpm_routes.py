"""Checkpoint-compatible native, official and differentiably routed full U-Nets."""
import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .fair_ddpm_space import Layout, OPTIONS, OUT, TIMES
from .io import read
from .model import Routes
from .operators import Arithmetic


def official_functions():
    # The upstream sampling CLI imports a training CLI which overrides CUDA_VISIBLE_DEVICES.
    # Load the author's operator definitions verbatim without the two CLI imports.
    path=Path("upstream/FSSDM/code/plain-inference/DDPM/plain_fssdm.py")
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    tree.body=[n for n in tree.body if not
        (isinstance(n,ast.Import) and any(a.name=="plain" for a in n.names)
        or isinstance(n,ast.ImportFrom) and n.module=="flax_ddpm.script_utils"
        or isinstance(n,ast.If))]
    ns={"__name__":"fair_ddpm_official_ops"}
    exec(compile(tree,str(path),"exec"),ns)
    return ns["approx3_silu"],ns["approx3_softmax"]


def time_rows(t):
    # TIMES is descending, so argmin resolves midpoints towards the larger time.
    return jnp.argmin(jnp.abs(t[:,None]-jnp.asarray(TIMES)),axis=1)


class Official(Routes):
    def __init__(self):
        super().__init__({}, {},dynamic=True)
        from aligned_fssdm_ops import silu,softmax
        self.act,self.softmax=silu,softmax

    def norm_gain(self,module,variance):
        from aligned_fssdm_ops import norm_gain
        return norm_gain(variance,module.epsilon)

    def silu(self,module,x,label):
        return self.act(x)

    def attention(self,module,x):
        return self.softmax(x,axis=-1)


class FullRoutes(Routes):
    def __init__(self,layout,codes=None):
        coeff=read("results/operator_coefficients.json")
        coeff["e_pow4"]={"kind":"pow4"}
        super().__init__(coeff,{},dynamic=True)
        self.ops=Arithmetic(jnp,parallel_lookup=True)
        self.layout=layout
        self.hard=None if codes is None else np.asarray(codes,np.int32)
        if self.hard is not None: layout.policies(self.hard)
        self.active=None

    def combine(self,module,label,f,x,apply):
        site=(module.scope.path_text.rstrip("/")+"/"+label).lstrip("/")
        slot=self.layout.slots[site,f]
        opts=OPTIONS[f]
        allowed=range(len(opts)) if self.hard is None else np.unique(self.hard[:,slot])
        if len(allowed)==1:
            return apply(opts[allowed[0]])
        weighted=None
        for k in allowed:
            weight=(self.active[:,slot,k] if self.hard is None else self.active[:,slot]==k)
            weight=weight.reshape((len(weight),)+(1,)*(x.ndim-1))
            value=weight*apply(opts[k])
            weighted=value if weighted is None else weighted+value
        return weighted

    def silu(self,m,x,label):
        return self.combine(m,label,0,x,lambda k:self.ops.scalar(x,self.specs[k]))

    def norm_gain(self,m,x):
        return self.combine(m,"groupnorm",3,x,lambda k:self.ops.table(x,self.specs[k]))

    def attention(self,m,x):
        z=x-jnp.max(x,axis=-1,keepdims=True)
        e=self.combine(m,"softmax",1,z,lambda k:self.ops.scalar(z,self.specs[k]))
        d=e.sum(-1,keepdims=True); b=x.shape[-1]
        def normalize(k):
            g=self.ops.table(d,self.specs[f"{k}_{b}"])
            y=e*g
            return y+jnp.maximum(1-d*g,0)/b if k=="r_residual" else y
        return self.combine(m,"softmax",2,e,normalize)


def predictor(bb, role, codes=None):
    if role=="native":
        return lambda w,x,t,y:bb.teacher.apply({"params":w},x,t,y)
    if role=="official":
        net=bb.model(Official())
        return lambda w,x,t,y:net.apply({"params":w},x,t,y)
    layout=Layout()
    if role=="uniform": codes=layout.uniform
    elif role=="selected" and codes is None: codes=read(OUT/"freeze.json")["codes"]
    if role not in ("uniform","selected","search"): raise ValueError(role)
    routes=FullRoutes(layout,codes)
    net=bb.model(routes)
    def forward(w,x,t,y,gates=None):
        choices=gates if routes.hard is None else jnp.asarray(routes.hard)
        routes.active=choices[time_rows(t)]
        try:
            return net.apply({"params":w},x,t,y)
        finally:
            routes.active=None
    return forward
