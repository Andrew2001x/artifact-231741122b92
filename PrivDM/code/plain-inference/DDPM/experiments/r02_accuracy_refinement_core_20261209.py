"""Current-R02 error/conditional-gradient refinement; original sources unchanged."""
from pathlib import Path
import json
import os
import sys
import time

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'secure_diff_nas').is_dir())
WORK=ROOT/'results/r02_accuracy_refinement_20261209'
BASE=ROOT/'results/plaintext_extended_after_secure_20261208'
sys.path[:0]=[str(ROOT/'implement-stage'),str(ROOT)]
import cifar10_three_generation_seeds_20261209 as legacy


def read(path):return legacy.load(path)
def save(path,value):return legacy.common.save(path,value)
def sha(path):return legacy.sha(path)
def now():return legacy.common.now()


def setup():
    module=legacy.import_worker('generate',9341,BASE)
    cfg,bb=module.setup('cifar10')
    return cfg,bb,module


def codes():
    from secure_diff_nas.joint_fss_space import Space,CHOICES
    import numpy as np
    p=read(WORK/'protocol.json');space=Space()
    rows=legacy.import_worker('generate',9341,BASE).policy_rows(p['r02']['policy'])
    result=[]
    for g,sites in enumerate(space.sites):
        group=[]
        for step in rows:
            group.append([CHOICES[g].index(step[s]['silu'] if g==0 else
                (step[s]['exp'],step[s]['recip']) if g==1 else step[s]['norm']) for s in sites])
        result.append(np.asarray(group,np.int32))
    space.validate(result)
    return result


def aux(smoke=False):
    import jax
    import jax.numpy as j
    import numpy as np
    import optax
    from flax import serialization
    cfg,bb,_=setup()
    from secure_diff_nas.all_approx_image_fit import ConditionalCritic
    from secure_diff_nas.all_approx import save_checkpoint
    from secure_diff_nas.datasets import load_dataset
    from secure_diff_nas.fair_ddpm_train import atomic_state
    out=WORK/('auxiliary-smoke' if smoke else 'auxiliary');out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    images,labels=load_dataset(cfg,'train')
    with np.load(cfg['split_indices']) as z:train=z['classifier_train'];valid=z['pilot']
    assert not np.intersect1d(train,valid).size
    net=ConditionalCritic(10);params=net.init(jax.random.PRNGKey(170042),j.zeros((1,32,32,3)),j.zeros(1,j.int32))['params']
    optimizer=optax.adamw(optax.cosine_decay_schedule(.001,6000,alpha=.05),weight_decay=1e-4)
    state=optimizer.init(params);best=params;best_acc=-1.;start=0
    path=out/'resume.msgpack'
    if path.exists():params,state,best,best_acc,start=serialization.from_bytes((params,state,best,best_acc,start),path.read_bytes())
    @jax.jit
    def update(w,st,x,y,key):
        keys=jax.random.split(key,len(x));padded=j.pad(x,((0,0),(4,4),(4,4),(0,0)),mode='reflect')
        def augment(a,k):
            k1,k2=jax.random.split(k);at=jax.random.randint(k1,(2,),0,9)
            a=jax.lax.dynamic_slice(a,(at[0],at[1],0),(32,32,3))
            return j.where(jax.random.bernoulli(k2),a[:,::-1],a)
        x=jax.vmap(augment)(padded,keys)
        def loss(q):return optax.softmax_cross_entropy_with_integer_labels(net.apply({'params':q},x,y)[1],y).mean()
        value,grad=jax.value_and_grad(loss)(w);delta,st=optimizer.update(grad,st,w)
        return optax.apply_updates(w,delta),st,value
    infer=jax.jit(lambda w,x:net.apply({'params':w},x,j.zeros(len(x),j.int32))[1].argmax(-1))
    begin=time.monotonic()
    target=3 if smoke else 6000
    for i in range(int(start),target):
        rng=np.random.default_rng(np.random.SeedSequence([170042,i]));ix=rng.choice(train,128,replace=False)
        params,state,loss=update(params,state,j.asarray(images[ix],j.float32)/127.5-1,j.asarray(labels[ix],j.int32),jax.random.PRNGKey(i+1000))
        if i==0 or (i+1)%500==0 or i+1==target:
            loss=float(loss);assert np.isfinite(loss)
            pred=np.concatenate([np.asarray(infer(params,j.asarray(images[v],j.float32)/127.5-1)) for v in np.array_split(valid,4)])
            acc=float(np.mean(pred==labels[valid]));
            if acc>best_acc:best_acc=acc;best=params;save_checkpoint(out/'weights.npz',best)
            save(out/'status.json',dict(step=i+1,target=target,loss=loss,holdout_accuracy=acc,best_accuracy=best_acc,elapsed_s=time.monotonic()-begin,updated=now()))
            atomic_state(path,(params,state,best,best_acc,i+1));print('AUX',i+1,loss,acc,flush=True)
    save(out/'complete.json',dict(status='pass',checkpoint=str(out/'weights.npz'),sha256=sha(out/'weights.npz'),
        train_n=len(train),validation_n=len(valid),updates=target,seed=170042,best_validation_accuracy=best_acc,
        labels='actual CIFAR10 training labels',training_indices='classifier_train',validation_indices='pilot',
        evaluation_classifier_used_for_gradients=False,completed=now()))


def cache(smoke=False):
    import jax
    import jax.numpy as j
    import numpy as np
    cfg,bb,module=setup();p=read(WORK/'protocol.json')
    from secure_diff_nas.all_approx import checkpoint,write_npz
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.model import noise
    w=checkpoint(p['r02']['checkpoint']);run=jax.jit(trajectory(forward_model(bb,'selected',codes()),bb))
    jobs=[('smoke-calibration',4,194403,290000000),('smoke-training',8,194404,290000100)] if smoke else [('calibration',500,194401,300000000),('training',2048,194402,310000000)]
    for name,n,seed,offset in jobs:
        out=WORK/(name+'.npz')
        if out.exists() and out.with_suffix('.json').exists():
            receipt=read(out.with_suffix('.json'))
            assert receipt['sha256']==sha(out) and receipt['n']==n and receipt['seed']==seed
            assert receipt['source_checkpoint_sha256']==p['r02']['checkpoint_sha256']
            continue
        parts=[];ids=np.arange(offset,offset+n,dtype=np.uint32);labels=np.arange(n,dtype=np.int32)%10
        for at in range(0,n,4):
            end=min(at+4,n);zz=noise(seed,ids[at:end],bb.image_shape);y=j.asarray(labels[at:end])
            zz=np.pad(np.asarray(zz),((0,4-len(y)),(0,0),(0,0),(0,0)),mode='edge')
            yy=np.pad(np.asarray(y),(0,4-len(y)),mode='edge')
            result=np.asarray(run(w,j.asarray(zz),j.asarray(yy)))[:end-at]
            assert np.isfinite(result).all()
            parts.append(np.concatenate([zz[:end-at,None],result],axis=1))
            if at%128==0:save(WORK/'cache-status.json',dict(phase=name,completed=end,target=n,updated=now()))
        write_npz(out,states=np.concatenate(parts),labels=labels,generation_ids=ids,seed=seed)
        save(out.with_suffix('.json'),dict(status='pass',n=n,seed=seed,sha256=sha(out),
            source_checkpoint_sha256=p['r02']['checkpoint_sha256'],source='new fixed currentR02 self-distillation trajectories; no deleted teacher cache',completed=now()))


def calibrate(smoke=False):
    import jax
    import jax.numpy as j
    import numpy as np
    from flax.traverse_util import flatten_dict
    cfg,bb,_=setup()
    from secure_diff_nas.joint_fss_routes import JointRoutes,new_attention
    from secure_diff_nas.joint_fss_space import Space,CHOICES,PAIR
    from secure_diff_nas.fair_ddpm_routes import time_rows
    from secure_diff_nas.operators import Arithmetic
    from secure_diff_nas.all_approx import checkpoint,GRID,write_npz
    space=Space();anchor=codes();w=checkpoint(read(WORK/'protocol.json')['r02']['checkpoint'])
    class Captured(JointRoutes):
        def silu(self,m,x,label):
            flat=x.reshape(-1);m.sow('capture','act_'+label,flat[::max(1,flat.size//128)][:128])
            return super().silu(m,x,label)
        def attention(self,m,x):
            ix=j.linspace(0,x.shape[-2]-1,4).astype(j.int32)
            m.sow('capture','attention_scores',x[:,ix,:])
            return super().attention(m,x)
        def observe(self,m,label,x,kind,rows=None):
            if kind=='groupnorm':
                v=x.reshape(len(x),-1,m.num_groups,x.shape[-1]//m.num_groups)
                v=v-v.mean((1,3),keepdims=True)
                ix=j.linspace(0,v.shape[1]-1,4).astype(j.int32)
                scale=m.get_variable('params','scale').reshape(m.num_groups,-1)
                bias=m.get_variable('params','bias').reshape(m.num_groups,-1)
                m.sow('capture','norm_centered',v[:,ix]*scale)
                m.sow('capture','norm_bias',bias)
            return {}
        def norm_gain(self,m,v):
            m.sow('capture','norm_variance',v.reshape(len(v),-1))
            return super().norm_gain(m,v)
    routes=Captured(space,anchor);model=bb.model(routes)
    def forward(w,x,t,y):
        routes.active=tuple(j.asarray(c)[time_rows(t)] for c in anchor)
        return model.apply({'params':w},x,t,y,mutable=['capture','intermediates'],
            capture_intermediates=lambda m,method:m.name=='to_qkv')
    evaluate=jax.jit(forward);ops=Arithmetic(np);specs=routes.specs
    sums=[np.zeros((5,len(sites),len(o)),np.float64) for sites,o in zip(space.sites,CHOICES)]
    energy=[np.zeros((5,len(sites)),np.float64) for sites in space.sites]
    with np.load(WORK/('smoke-calibration.npz' if smoke else 'calibration.npz')) as pack:states=pack['states'];labels=pack['labels']
    for at in range(0,len(states),4):
        y=j.asarray(labels[at:at+4]);targets=states[at:at+4]
        for ti,t in enumerate(GRID):
            _,cap=evaluate(w,j.asarray(targets[:,ti]),j.full(len(y),t,j.int32),y)
            capture=flatten_dict(cap['capture']);inter=flatten_dict(cap['intermediates'])
            for g,sites in enumerate(space.sites):
                for si,site in enumerate(sites):
                    parent,label=site.rsplit('/',1) if '/' in site else ('',site)
                    prefix=tuple(parent.split('/')) if parent else ()
                    if g==0:
                        x=np.asarray(capture[prefix+('act_'+label,)][0]);truth=x/(1+np.exp(-np.clip(x,-80,80)))
                        values=[np.maximum(x,0) if op=='s_relu' else .5*x if op=='s_half' else ops.scalar(x,specs[op]) for op in CHOICES[g]]
                    elif g==1:
                        x=np.asarray(capture[prefix+('attention_scores',)][0]);qkv=np.asarray(inter[prefix+('to_qkv','__call__')][0])
                        v=np.split(qkv,3,axis=-1)[2].reshape(len(y),-1,qkv.shape[-1]//3)[...,:32]
                        prob=np.exp(x-x.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True)
                        truth=np.matmul(prob,v);values=[]
                        for op in CHOICES[g]:
                            if op==PAIR[-2]:
                                z=np.clip(x,-1,1);a=(1+.5*(z-z.mean(-1,keepdims=True)))/x.shape[-1]
                            elif op==PAIR[-1]:
                                z=x-x.mean(-1,keepdims=True);a=1+z+.5*z*z
                                a=a*ops.table(a.mean(-1,keepdims=True),specs['r_secant_'+str(x.shape[-1])])/x.shape[-1]
                            else:a=ops.softmax(x,specs,*op)
                            values.append(np.matmul(a,v))
                    else:
                        x=np.asarray(capture[prefix+('norm_variance',)][0]);center=np.asarray(capture[prefix+('norm_centered',)][0]);bias=np.asarray(capture[prefix+('norm_bias',)][0])
                        truth=center*(1/np.sqrt(x))[:,None,:,None]+bias
                        values=[center*ops.table(x,specs[op])[:,None,:,None]+bias for op in CHOICES[g]]
                    energy[g][ti,si]+=float(np.square(truth.astype(np.float64)).sum())
                    for k,value in enumerate(values):sums[g][ti,si,k]+=float(np.square(value.astype(np.float64)-truth).sum())
        if at%40==0:save(WORK/'calibration-status.json',dict(completed=min(at+4,len(states)),target=len(states),updated=now()))
    arrays={f'group-{g}':s/np.maximum(e[...,None],1e-12) for g,(s,e) in enumerate(zip(sums,energy))}
    assert all(np.isfinite(v).all() for v in arrays.values())
    dest=WORK/('smoke-errors.npz' if smoke else 'current-errors.npz')
    write_npz(dest,**arrays)
    save(dest.with_suffix('.json'),dict(status='pass',n=len(states),independent_time_rows=True,
        reference='SiLU function, attention PV with actual currentQKV (first32 V channels), affine GroupNorm outputs sampled4spatialpoints',
        source='currentR02 forward states and weights',completed=now()))


def sensitivity(direction,smoke=False):
    import jax
    import jax.numpy as j
    import numpy as np
    import optax
    cfg,bb,_=setup()
    from secure_diff_nas.all_approx import checkpoint,write_npz
    from secure_diff_nas.all_approx_image_fit import ConditionalCritic
    from secure_diff_nas.joint_fss_routes import JointRoutes,forward_model
    from secure_diff_nas.joint_fss_space import Space,CHOICES
    from secure_diff_nas.fair_ddpm_routes import time_rows
    from secure_diff_nas.joint_fss_train import trajectory
    space=Space();anchor=codes();groups={'activation':(0,),'attention':(1,),'norm':(2,),'joint':(0,1,2)}[direction]
    aux=ConditionalCritic(10);a=checkpoint(WORK/('auxiliary-smoke' if smoke else 'auxiliary')/'weights.npz');w=checkpoint(read(WORK/'protocol.json')['r02']['checkpoint'])
    class Local(JointRoutes):
        def mix(self,m,label,g,apply):
            if g in groups:return super().mix(m,label,g,apply)
            site=(m.scope.path_text.rstrip('/')+'/'+label).lstrip('/');slot=self.space.slots[g][site]
            current=j.asarray(anchor[g])[self.rows,slot];result=None
            for k in np.unique(anchor[g][:,slot]):
                value=apply(CHOICES[g][k]);part=(current==k).reshape((len(current),)+(1,)*(value.ndim-1))*value
                result=part if result is None else result+part
            return result
    routes=Local(space,None);model=bb.model(routes)
    def predict(w,x,t,y,probs):
        routes.rows=time_rows(t);routes.active=tuple(p[routes.rows] for p in probs)
        return model.apply({'params':w},x,t,y)
    hot=tuple(j.asarray(np.eye(len(o),dtype=np.float32)[c]) for o,c in zip(CHOICES,anchor))
    def loss(probs,w,states,y):
        pred=trajectory(lambda w,x,t,y:predict(w,x,t,y,probs),bb)(w,states[:,0],y)
        scale=j.maximum(j.mean(states[:,1:]**2,axis=(0,2,3,4),keepdims=True),.01)
        ce=optax.softmax_cross_entropy_with_integer_labels(aux.apply({'params':a},j.clip(pred[:,-1],-1,1),y)[1],y).mean()
        return ce+10*j.mean((pred-states[:,1:])**2/scale)
    evaluate=jax.jit(jax.value_and_grad(loss,0))
    with np.load(WORK/('smoke-calibration.npz' if smoke else 'calibration.npz')) as z:states=z['states'];labels=z['labels']
    parity=None
    if smoke:
        hard=jax.jit(trajectory(forward_model(bb,'selected',anchor),bb))
        soft=jax.jit(trajectory(lambda w,x,t,y:predict(w,x,t,y,hot),bb))
        xx=j.asarray(states[:1,0]);yy=j.asarray(labels[:1],j.int32)
        a_h=np.asarray(hard(w,xx,yy));a_s=np.asarray(soft(w,xx,yy))
        parity=float(np.max(np.abs(a_h-a_s)));assert np.mean((a_h-a_s)**2)<1e-7 and parity<1e-3,parity
    total=[np.zeros_like(np.asarray(p),np.float64) for p in hot];begin=time.monotonic();values=[]
    n=1 if smoke else 128
    for i in range(n):
        index=(i*37+{'activation':0,'attention':1,'norm':2,'joint':3}[direction])%len(states)
        value,gradient=evaluate(hot,w,j.asarray(states[index:index+1]),j.asarray(labels[index:index+1],j.int32))
        value=float(value);assert np.isfinite(value)
        for g,a_grad in enumerate(gradient):
            v=np.asarray(a_grad);assert np.isfinite(v).all();total[g]+=v
        values.append(value)
        if i%8==0:save(WORK/('sensitivity-'+direction+'-status.json'),dict(completed=i+1,target=n,elapsed_s=time.monotonic()-begin,updated=now()))
    dest=WORK/(('smoke-gradient' if smoke else 'sensitivity-'+direction)+'.npz')
    write_npz(dest,**{f'gradient-{g}':v/n for g,v in enumerate(total)})
    result=dict(status='pass',direction=direction,n=n,elapsed_s=time.monotonic()-begin,
        source_checkpoint_sha256=read(WORK/'protocol.json')['r02']['checkpoint_sha256'],loss=float(np.mean(values)),
        objective='frozen independent auxiliary classCE +10normalized currentR02 trajectory retention',one_hot_vs_hard_max_abs=parity,completed=now())
    save(dest.with_suffix('.json'),result)
    print('CURRENT_R02_GRADIENT_PASS',json.dumps(result),flush=True)


def train(key,target,smoke=False):
    import jax
    import jax.numpy as j
    import numpy as np
    import optax
    from flax import serialization
    cfg,bb,_=setup()
    from secure_diff_nas.all_approx import checkpoint,save_checkpoint,GRID,PREV
    from secure_diff_nas.all_approx_image_fit import ConditionalCritic
    from secure_diff_nas.joint_fss_routes import forward_model
    from secure_diff_nas.joint_fss_train import trajectory
    from secure_diff_nas.datasets import load_dataset
    from secure_diff_nas.fair_ddpm_train import atomic_state
    p=read(WORK/'protocol.json');roster=read(WORK/'roster.json') if not smoke else {}
    record=p['r02']
    conf=codes() if key in ['R02-control','smoke'] else roster['candidates'][key]
    predict=forward_model(bb,'selected',conf)
    run=trajectory(predict,bb);w=checkpoint(record['checkpoint']);aux=ConditionalCritic(10);a=checkpoint(WORK/('auxiliary-smoke' if smoke else 'auxiliary')/'weights.npz')
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(5e-6,weight_decay=1e-5));state=(w,optimizer.init(w),w)
    out=WORK/('smoke-training' if smoke else 'training/'+key);out.mkdir(parents=True,exist_ok=True)
    start=0;resume=out/'resume.msgpack'
    if resume.exists() and not smoke:state,start=serialization.from_bytes((state,0),resume.read_bytes())
    with np.load(WORK/('smoke-training.npz' if smoke else 'training.npz')) as z:states=z['states'];labels=z['labels']
    real,real_y=load_dataset(cfg,'train')
    with np.load(cfg['split_indices']) as z:ix=z['classifier_train']
    classes=[ix[real_y[ix]==c] for c in range(10)]
    def loss(w,s,y,real,t,a_t):
        pred=run(w,s[:,0],y);truth=s[:,1:]
        scale=j.maximum(j.mean(truth**2,axis=(0,2,3,4),keepdims=True),.01)
        ce=optax.softmax_cross_entropy_with_integer_labels(aux.apply({'params':a},j.clip(pred[:,-1],-1,1),y)[1],y).mean()
        noisy=j.sqrt(a_t)*real+j.sqrt(1-a_t)*s[:,0]
        eps=predict(w,noisy,j.full(y.shape,t,j.int32),y)
        return ce+10*j.mean((pred-truth)**2/scale)+j.mean((pred[:,-1]-truth[:,-1])**2)+.05*j.mean((eps-s[:,0])**2)
    @jax.jit
    def update(st,s,y,real,t,a_t):
        w,os_,ema=st;arrays=(s.reshape((-1,2,*s.shape[1:])),y.reshape((-1,2)),real.reshape((-1,2,*real.shape[1:])))
        def chunk(acc,b):
            value,grad=jax.value_and_grad(loss)(w,*b,t,a_t)
            return jax.tree_util.tree_map(j.add,acc,grad),value
        grad,values=jax.lax.scan(chunk,jax.tree_util.tree_map(j.zeros_like,w),arrays)
        grad=jax.tree_util.tree_map(lambda v:v/len(values),grad)
        delta,os_=optimizer.update(grad,os_,w);w=optax.apply_updates(w,delta)
        ema=jax.tree_util.tree_map(lambda v,u:.99*v+.01*u,ema,w)
        return (w,os_,ema),values.mean()
    begin=time.monotonic();limit=3 if smoke else target
    for i in range(int(start),limit):
        rng=np.random.default_rng(np.random.SeedSequence([735993,i]));chosen=rng.integers(len(states),size=8)
        y=labels[chosen];real_ix=[rng.choice(classes[int(c)]) for c in y];slot=i%5
        state,value=update(state,j.asarray(states[chosen]),j.asarray(y,j.int32),j.asarray(real[real_ix],j.float32)/127.5-1,int(GRID[slot]),float(bb.alpha[GRID[slot]]))
        value=float(value);assert np.isfinite(value)
        if i==start or (i+1)%25==0 or i+1==limit:
            save(out/'status.json',dict(step=i+1,target=limit,elapsed_s=time.monotonic()-begin,loss=value,updated=now()))
            print('ADAPT',key,i+1,value,time.monotonic()-begin,flush=True)
        if not smoke and ((i+1)%100==0 or i+1==limit):atomic_state(resume,(state,i+1))
    dest=out/('weights-'+str(limit)+'.npz');save_checkpoint(dest,state[2])
    save(out/('complete-'+str(limit)+'.json'),dict(status='pass',checkpoint=str(dest),checkpoint_sha256=sha(dest),
        updates=limit,source_checkpoint=record['checkpoint'],source_checkpoint_sha256=record['checkpoint_sha256'],
        source='same fixed R02 for all candidate policies and R02 control',
        seed=735993,codes=None if conf is None else [np.asarray(c).tolist() for c in conf],elapsed_s=time.monotonic()-begin,
        objective='auxiliary classCE +10normalized selftrajectory MSE + finalimage MSE +0.05realdata epsilon MSE',completed=now()))
    print('ADAPT_PASS',key,limit,flush=True)
