"""Inspect the failed first real training batch; not an extra selection run."""
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runner
dataset=sys.argv[1];cfg=runner.setup(dataset)
import jax
import jax.numpy as jnp
import numpy as np
import aligned_fssdm_ops as ops
from secure_diff_nas.model import Backbone
from secure_diff_nas.all_approx import checkpoint
from secure_diff_nas.joint_fss_train import Batches
from secure_diff_nas.fair_ddpm_routes import Official

original_norm=Official.norm_gain
original_att=Official.attention
def norm(self,module,v):
    r=original_norm(self,module,v)
    jax.debug.print('N '+module.scope.path_text+' var {a} {b} gain {c} {d}',a=jnp.min(v),b=jnp.max(v),c=jnp.min(r),d=jnp.max(r))
    return r
def attention(self,module,x):
    e=ops.exponential(x-x.max(-1,keepdims=True));d=e.sum(-1,keepdims=True)
    jax.debug.print('A '+module.scope.path_text+' x {a} {b} d {c} {d}',a=jnp.min(x),b=jnp.max(x),c=jnp.min(d),d=jnp.max(d))
    return original_att(self,module,x)
Official.norm_gain=norm;Official.attention=attention
bb=Backbone(cfg);data=Batches(cfg,bb,3342);batch=data.batch('transition',0)
net=bb.model(Official());weights=checkpoint(cfg['common_start_checkpoint'])
predict=jax.jit(lambda w,x,t,y:net.apply({'params':w},x,t,y))
value=np.asarray(predict(weights,*[jnp.asarray(v[:4]) for v in batch[:3]]))
print('output finite',np.isfinite(value).all(),np.nanmin(value),np.nanmax(value),flush=True)
v=jnp.array([1e-6,1e-5,.01,.1,1.,10.,100.])
print('gain sample',np.asarray(ops.norm_gain(v,1e-6)),flush=True)
