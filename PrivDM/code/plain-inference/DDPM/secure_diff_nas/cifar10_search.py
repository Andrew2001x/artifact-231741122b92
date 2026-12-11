"""CIFAR site/timestep circuit search with disjoint weight and architecture batches."""
import os
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from .all_approx import cfg_data,checkpoint
from .datasets import load_dataset,require_secure_backend
from .fair_ddpm_train import TrainingData,atomic_state,write_status
from .fair_ddpm_objective import COST_FIELDS,search_loss
from .io import read,save,sha
from .joint_fss_space import OUT,OLD,START,SEARCH,CHOICES,GROUPS,Space,Prices
from .joint_fss_routes import forward_model
from .model import Backbone,noise


def sharing_shape(mask,mode):
    return ((1 if mode in ('uniform','location') else 5),
            (1 if mode in ('uniform','timestep') else mask.shape[1]),mask.shape[2])


def timestep_shared_gradients(gradients):
    """Chain rule for logits broadcast across network locations (sum, not mean)."""
    return tuple(jnp.sum(value,axis=1,keepdims=True) for value in gradients)


def project_shared(costs,logits,valid,mode):
    if mode=='full':return costs.project(logits,valid)
    from scipy.optimize import Bounds,LinearConstraint,milp
    from scipy.sparse import block_diag,csr_matrix,vstack
    prices=[];masks=[];scores=[];sizes=[]
    for a,mask,delta in zip(logits,valid,costs.delta):
        rt,rn,k=a.shape;sizes.append(a.shape)
        grouped=np.zeros((rt,rn,k,5));legal=np.ones(a.shape,bool)
        for t in range(5):
            for site in range(delta.shape[0]):
                ti=0 if rt==1 else t;si=0 if rn==1 else site
                grouped[ti,si]+=delta[site];legal[ti,si]&=mask[t,site]
        prices.append(grouped.reshape(-1,5));masks.append(legal.ravel());scores.append(a.ravel())
    scores=np.concatenate(scores);masks=np.concatenate(masks)
    one=block_diag([np.kron(np.eye(rt*rn),np.ones(k)) for rt,rn,k in sizes],format='csr')
    resource=np.concatenate(prices).T/costs.budgets[:,None]
    constraint=LinearConstraint(vstack([one,csr_matrix(resource)]),
                np.r_[np.ones(one.shape[0]),np.full(5,-np.inf)],
                np.r_[np.ones(one.shape[0]),1-costs.anchor/costs.budgets])
    result=milp(-scores,integrality=np.ones(len(scores)),bounds=Bounds(0,masks.astype(float)),
                constraints=constraint,options={'time_limit':90,'mip_rel_gap':.002})
    method='budget-constrained tied scores'
    if result.x is None:
        from scipy.sparse import hstack
        mat=hstack([vstack([one,csr_matrix(resource)]),
                    csr_matrix(np.r_[np.zeros(one.shape[0]),-np.ones(5)][:,None])])
        result=milp(np.r_[-scores/(max(1.,abs(scores).sum())*1000),1.],
            integrality=np.r_[np.ones(len(scores)),0],bounds=Bounds(0,np.r_[masks.astype(float),np.inf]),
            constraints=LinearConstraint(mat,constraint.lb,constraint.ub),
            options={'time_limit':90,'mip_rel_gap':.002})
        if result.x is None:raise RuntimeError('restricted space has no numerical incumbent: '+result.message)
        method='minimum predicted budget overrun; requires measured feasibility'
    codes=[];offset=0
    for shape,mask in zip(sizes,valid):
        n=int(np.prod(shape));small=result.x[offset:offset+n].reshape(shape).argmax(-1);offset+=n
        codes.append(np.broadcast_to(small,mask.shape[:2]).copy())
    costs.projection=dict(method=method,sharing=mode,solver_status=int(result.status))
    return codes


def reference(cfg):
    bb=Backbone(cfg);images,labels=load_dataset(cfg,'train')
    with np.load(cfg['split_indices']) as splits:ids=splits['calibration']
    times=np.asarray(cfg['student_timesteps'],np.int32)
    evaluate=jax.jit(lambda x,t,y:bb.teacher.apply({'params':bb.weights},x,t,y))
    total=0.;count=0
    for offset in range(0,len(ids),8):
        ix=ids[offset:offset+8];t=times[np.arange(offset,offset+len(ix))%5]
        eps=noise(730520,ix,bb.image_shape);alpha=jnp.asarray(bb.alpha)[t,None,None,None]
        x=jnp.sqrt(alpha)*(images[ix].astype(np.float32)/127.5-1)+jnp.sqrt(1-alpha)*eps
        error=np.asarray(evaluate(x,jnp.asarray(t),jnp.asarray(labels[ix],jnp.int32))-eps)
        total+=float(np.square(error,dtype=np.float64).sum());count+=error.size
    value=total/count
    if not np.isfinite(value) or value<=0:raise ValueError('invalid frozen denoising reference')
    save(OLD/'quality-reference.json',dict(mse=value,checkpoint_sha256=sha(START),
         split='calibration',examples=len(ids),noise_seed=730520,official_test_used=False))


def search(rank):
    cfg=cfg_data();require_secure_backend(cfg)
    mode=os.environ.get('FDM_SEARCH_SHARING','full')
    if mode not in ('full','uniform','location','timestep'):raise ValueError(mode)
    space=Space();bb=Backbone(cfg);predict=forward_model(bb,'search')
    baseline=read(OUT/'cost-anchor-fssdm.json')['metrics']
    costs=Prices(space,read(OUT/'new-prices.json'),[baseline[k] for k in COST_FIELDS])
    ref=float(read(OLD/'quality-reference.json')['mse'])
    raw_masks=[]
    for value in space.valid:
        mask=value
        if mode in ('uniform','location'):mask=mask.all(0,keepdims=True)
        if mode in ('uniform','timestep'):mask=mask.all(1,keepdims=True)
        if not mask.any(-1).all():raise ValueError('no common numerical candidate in tied search group')
        raw_masks.append(mask)
    masks=tuple(jnp.asarray(value) for value in raw_masks)
    seed=SEARCH[rank];formal=int(cfg.get('search_updates',2000))
    cap=int(os.environ.get('FDM_SEARCH_UPDATES',formal));batch=32;micro=4;pieces=batch//micro
    base=OUT if mode=='full' else OUT/'ablations'/mode
    folder=base/(f'search-{rank}' if cap==formal else f'search-smoke-{rank}')
    folder.mkdir(parents=True,exist_ok=True)
    weights=checkpoint(START);alpha=tuple(jnp.zeros(mask.shape,jnp.float32) for mask in masks)
    weight_opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-4,weight_decay=1e-4))
    arch_opt=optax.adam(.02)
    state=(weights,alpha,weight_opt.init(weights),arch_opt.init(alpha))
    specification=dict(seed=seed,updates=cap,temperature_horizon=formal,batch=batch,micro=micro,sharing=mode,
         candidate_updates=cfg.get('search_candidate_updates',[]),evaluation_protocol=cfg.get('evaluation_protocol','multi_seed'),
         source_sha256=sha(START),baseline=sha(OUT/'cost-anchor-fssdm.json'),
         prices=sha(OUT/'new-prices.json'),routes=sha(OUT/'route-check.json'),
         weight_split='classifier_train',architecture_split='architecture_fit')
    path=folder/'config.json'
    if path.exists() and read(path)!=specification:raise ValueError('search configuration changed')
    save(path,specification)
    def probabilities(logits,tau):
        return tuple(jnp.broadcast_to(jax.nn.softmax(jnp.where(mask,value/tau,-jnp.inf),-1),valid.shape)
                     for mask,value,valid in zip(masks,logits,space.valid))
    def objective(w,a,x,t,y,eps,tau):
        p=probabilities(a,tau);mse=jnp.square(predict(w,x,t,y,p)-eps).mean()
        ratios=costs.estimates(p,jnp)/jnp.asarray(costs.budgets)
        return search_loss(mse,ref,ratios,jnp),(mse,ratios)
    weight_grad=jax.value_and_grad(objective,0,has_aux=True)
    arch_grad=jax.value_and_grad(objective,1,has_aux=True)
    times=jnp.asarray(cfg['student_timesteps'],jnp.int32)
    def make_batch(images,y,key):
        tk,nk=jax.random.split(key);t=times[jax.random.randint(tk,(batch,),0,5)]
        eps=jax.random.normal(nk,images.shape);a=jnp.asarray(bb.alpha)[t,None,None,None]
        x=jnp.sqrt(a)*(images.astype(jnp.float32)/127.5-1)+jnp.sqrt(1-a)*eps
        return tuple(v.reshape((pieces,micro)+v.shape[1:]) for v in (x,t,y,eps))
    @jax.jit
    def update(state,images,y,arch_images,arch_y,key,tau):
        w,a,ws,as_=state;k1,k2=jax.random.split(key)
        def weights_chunk(acc,values):
            (_,aux),grad=weight_grad(w,a,*values,tau)
            return jax.tree_util.tree_map(jnp.add,acc,grad),aux
        grad,_=jax.lax.scan(weights_chunk,jax.tree_util.tree_map(jnp.zeros_like,w),make_batch(images,y,k1))
        grad=jax.tree_util.tree_map(lambda x:x/pieces,grad)
        change,ws=weight_opt.update(grad,ws,w);w=optax.apply_updates(w,change)
        def architecture_chunk(acc,values):
            (_,aux),grad=arch_grad(w,a,*values,tau)
            return jax.tree_util.tree_map(jnp.add,acc,grad),aux
        grad,info=jax.lax.scan(architecture_chunk,jax.tree_util.tree_map(jnp.zeros_like,a),make_batch(arch_images,arch_y,k2))
        grad=jax.tree_util.tree_map(lambda x:x/pieces,grad)
        change,as_=arch_opt.update(grad,as_,a);a=optax.apply_updates(a,change)
        return (w,a,ws,as_),info[0].mean(),info[1].mean(0)
    if mode=='timestep':
        # Give the compiler site-shaped inputs rather than fusing the reverse
        # broadcast into the entire U-Net gradient. The optimizer still has
        # exactly one logit vector per timestep and family.
        @jax.jit
        def weight_step(w,expanded,ws,images,y,key,tau):
            def chunk(acc,values):
                (_,aux),grad=weight_grad(w,expanded,*values,tau)
                return jax.tree_util.tree_map(jnp.add,acc,grad),aux
            grad,_=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,w),make_batch(images,y,key))
            grad=jax.tree_util.tree_map(lambda value:value/pieces,grad)
            change,ws=weight_opt.update(grad,ws,w)
            return optax.apply_updates(w,change),ws
        @jax.jit
        def architecture_step(w,expanded,images,y,key,tau):
            def chunk(acc,values):
                (_,aux),grad=arch_grad(w,expanded,*values,tau)
                return jax.tree_util.tree_map(jnp.add,acc,grad),aux
            grad,info=jax.lax.scan(chunk,jax.tree_util.tree_map(jnp.zeros_like,expanded),make_batch(images,y,key))
            return jax.tree_util.tree_map(lambda value:value/pieces,grad),info[0].mean(),info[1].mean(0)
        def update(state,images,y,arch_images,arch_y,key,tau):
            w,a,ws,as_=state;k1,k2=jax.random.split(key)
            expanded=tuple(jnp.broadcast_to(value,valid.shape) for value,valid in zip(a,space.valid))
            w,ws=weight_step(w,expanded,ws,images,y,k1,tau)
            gradient,mse,ratio=architecture_step(w,expanded,arch_images,arch_y,k2,tau)
            gradient=timestep_shared_gradients(gradient)
            change,as_=arch_opt.update(gradient,as_,a)
            return (w,optax.apply_updates(a,change),ws,as_),mse,ratio
    data=TrainingData(cfg,seed)
    with np.load(cfg['split_indices']) as splits:arch_ids=splits['architecture_fit']
    if np.intersect1d(data.ids,arch_ids).size:raise ValueError('weight/architecture splits overlap')
    resume=folder/'resume.msgpack';start=0;spent=0.
    if resume.exists():state,start,spent=serialization.from_bytes((state,0,0.),resume.read_bytes())
    begin=time.monotonic();key=jax.random.PRNGKey(seed+735193)
    for i in range(int(start),cap):
        images,y=data.batch(i);images,y=images[:batch],y[:batch]
        rng=np.random.default_rng(np.random.SeedSequence([seed,i,519]))
        ix=rng.choice(arch_ids,batch,replace=False)
        state,mse,ratio=update(state,images,y,data.images[ix],data.labels[ix].astype(np.int32),
                              jax.random.fold_in(key,i),1.-.6*i/(formal-1))
        if not np.isfinite(np.r_[float(mse),np.asarray(ratio)]).all():raise FloatingPointError(i)
        elapsed=spent+time.monotonic()-begin
        if i==0 or (i+1)%16==0:
            write_status(folder,i+1,cap,elapsed,phase='joint search',mse=float(mse),ratios=np.asarray(ratio).tolist())
        if (i+1)%32==0 or i+1==cap:atomic_state(resume,(state,i+1,elapsed))
        if i+1 in cfg.get('search_candidate_updates',(640,1280)):
            np.savez(folder/f'logits-{i+1}.npz',**dict(zip(GROUPS,map(np.asarray,state[1]))))
    if cap!=formal:
        save(folder/'complete.json',dict(**specification,finite=True));return
    logits=tuple(np.asarray(value) for value in state[1])
    np.savez(folder/'architecture-scores.npz',**dict(zip(GROUPS,logits)))
    codes=project_shared(costs,logits,space.valid,mode);space.validate(codes)
    candidates=[]
    for step in cfg.get('search_candidate_updates',[]):
        path=folder/f'logits-{step}.npz'
        if not path.exists():raise ValueError('missing candidate architecture checkpoint: '+str(path))
        with np.load(path) as pack:values=tuple(pack[group] for group in GROUPS)
        candidate=project_shared(costs,values,space.valid,mode);space.validate(candidate)
        candidates.append(dict(update=int(step),codes=[value.tolist() for value in candidate]))
    save(folder/'result.json',dict(**specification,codes=[value.tolist() for value in codes],
         projection=costs.projection,estimated=costs.discrete(codes).tolist(),
         predicted_feasible=bool(np.all(costs.discrete(codes)<=costs.budgets)),candidate_checkpoints=candidates))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('task',choices=['reference','search']);p.add_argument('--rank',type=int,default=0)
    a=p.parse_args();reference(cfg_data()) if a.task=='reference' else search(a.rank)
