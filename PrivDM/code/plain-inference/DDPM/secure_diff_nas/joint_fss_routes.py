"""Differentiable and discrete dispatch use the same plaintext candidate functions."""
import jax
import jax.numpy as jnp
import numpy as np

from .fair_ddpm_routes import predictor, time_rows
from .joint_fss_space import ACT, CHOICES, COEFFICIENTS, NORM, PAIR, Space
from .io import read
from .model import Routes
from .operators import Arithmetic


def new_attention(x, choice, ops, specs):
    n=x.shape[-1]
    if choice==PAIR[-2]:
        bounded=jnp.clip(x,-1.,1.)
        return (1+.5*(bounded-bounded.mean(-1,keepdims=True)))/n
    if choice!=PAIR[-1]: raise ValueError(choice)
    u=x-x.mean(-1,keepdims=True)
    weights=1+u+.5*u*u
    gain=ops.table(weights.mean(-1,keepdims=True),specs[f"r_secant_{n}"])
    return weights*(gain/n)


class JointRoutes(Routes):
    def __init__(self, space, codes):
        specs=read(COEFFICIENTS)
        specs["e_pow4"]={"kind":"pow4"}
        super().__init__(specs,{},dynamic=True)
        self.ops=Arithmetic(jnp,parallel_lookup=True)
        self.space=space
        self.hard=None if codes is None else tuple(np.asarray(c) for c in codes)
        if self.hard is not None: space.validate(self.hard)
        self.active=None

    def mix(self,m,label,g,apply):
        site=(m.scope.path_text.rstrip("/")+"/"+label).lstrip("/")
        i=self.space.slots[g][site]
        options=CHOICES[g]
        ks=range(len(options)) if self.hard is None else np.unique(self.hard[g][:,i])
        if len(ks)==1: return apply(options[ks[0]])
        result=None
        for k in ks:
            value=apply(options[k])
            p=(self.active[g][:,i,k] if self.hard is None else self.active[g][:,i]==k)
            term=p.reshape((len(p),)+(1,)*(value.ndim-1))*value
            result=term if result is None else result+term
        return result

    def silu(self,m,x,label):
        def apply(kind):
            if kind=="s_relu": return jax.nn.relu(x)
            if kind=="s_half": return .5*x
            return self.ops.scalar(x,self.specs[kind])
        return self.mix(m,label,0,apply)

    def norm_gain(self,m,variance):
        return self.mix(m,"groupnorm",2,lambda k:self.ops.table(variance,self.specs[k]))

    def attention(self,m,x):
        cached={}
        def apply(pair):
            if pair in PAIR[-2:]: return new_attention(x,pair,self.ops,self.specs)
            exp,rec=pair
            if exp not in cached:
                weights=self.ops.scalar(x-x.max(-1,keepdims=True),self.specs[exp])
                cached[exp]=(weights,weights.sum(-1,keepdims=True))
            weights,denom=cached[exp]
            inv=self.ops.table(denom,self.specs[f"{rec}_{x.shape[-1]}"])
            out=weights*inv
            return out+jnp.maximum(1-denom*inv,0)/x.shape[-1] if rec=="r_residual" else out
        return self.mix(m,"softmax",1,apply)


def forward_model(bb, role, codes=None):
    if role=="official": return predictor(bb,"official")
    if role not in ("search","selected") or (role=="selected")!=(codes is not None):
        raise ValueError(role)
    routes=JointRoutes(Space(),codes)
    model=bb.model(routes)
    def forward(w,x,t,y,probs=None):
        values=probs if routes.hard is None else routes.hard
        routes.active=tuple(jnp.asarray(a)[time_rows(t)] for a in values)
        try:
            return model.apply({"params":w},x,t,y)
        finally:
            routes.active=None
    return forward
