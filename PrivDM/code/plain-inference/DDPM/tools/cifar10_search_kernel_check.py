"""Numerical checks of tied MILP constraints and batch-preserving training kernels."""
import os
os.environ.setdefault('FDM_CONFIG','secure_diff_nas/configs/cifar10_search.yaml')
import types
import numpy as np
import jax
import jax.numpy as jnp
from secure_diff_nas.cifar10_search import project_shared
from secure_diff_nas.joint_fss_train import prepare_stage
from secure_diff_nas.diffusion_schedule import build
from secure_diff_nas.cli import config
from pathlib import Path


class Costs:
    anchor=np.zeros(5);budgets=np.full(5,4.)
    delta=[np.broadcast_to(np.asarray([.01,.05,.3])[None,:,None],(n,3,5)).copy() for n in (2,3,1)]


def main():
    costs=Costs();valid=[np.ones((5,len(d),3),bool) for d in costs.delta]
    valid[0][2,1,2]=False
    for mode in ('uniform','location','timestep'):
        scores=[np.broadcast_to(np.arange(3),(1 if mode in ('uniform','location') else 5,
                1 if mode in ('uniform','timestep') else len(d),3)).copy() for d in costs.delta]
        codes=project_shared(costs,scores,valid,mode)
        measured=sum(np.einsum('tsk,skm->m',np.eye(3)[c],d) for c,d in zip(codes,costs.delta))
        assert np.all(measured<=costs.budgets+1e-8)
        for c in codes:
            if mode in ('uniform','location'):assert np.all(c==c[:1])
            if mode in ('uniform','timestep'):assert np.all(c==c[:,:1])
        for c,v in zip(codes,valid):assert np.take_along_axis(v,c[...,None],-1).all()
        print('tied MILP',mode,measured,flush=True)
    cfg=config(Path(os.environ['FDM_CONFIG']));alpha=np.asarray(build(cfg)['alpha_bar'],np.float32)
    common=dict(num_classes=10);cifar=types.SimpleNamespace(spec=types.SimpleNamespace(name='cifar10',**common),alpha=alpha,image_shape=(4,4,3))
    legacy=types.SimpleNamespace(spec=types.SimpleNamespace(name='mnist',**common),alpha=alpha,image_shape=(4,4,3))
    w=dict(scale=jnp.asarray(.1),bias=jnp.asarray(.01))
    predict=lambda w,x,t,y:w['scale']*x+w['bias']
    x=jax.random.normal(jax.random.PRNGKey(53),(32,4,4,3))*.1;labels=jnp.arange(32,dtype=jnp.int32)%10
    batches={'transition':(x,jnp.full((32,),601),labels,x[:24]*.7,x[24:],alpha[601],alpha[401]),
             'terminal':(jnp.repeat(x[:8,None],6,axis=1),labels[:8]),'image':(x,labels,x*.7,x*.9)}
    for phase,batch in batches.items():
        states=[];updates=[]
        for bb in (cifar,legacy):
            state,update=prepare_stage(phase,predict,bb,w,3342);states.append(state);updates.append(update)
        for iteration in range(2):
            states[0],a=updates[0](states[0],*batch);states[1],b=updates[1](states[1],*batch)
            np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
            for left,right in zip(jax.tree_util.tree_leaves(states[0][0]),jax.tree_util.tree_leaves(states[1][0])):
                np.testing.assert_allclose(left,right,rtol=2e-5,atol=2e-6)
        print('microbatch/full batch parity',phase,np.asarray(a),flush=True)


if __name__=='__main__':main()
