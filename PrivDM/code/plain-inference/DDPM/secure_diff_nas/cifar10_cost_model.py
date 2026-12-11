"""Build CIFAR numerical masks and freeze a shape-matched five-resource estimator."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

from .cli import config
from .io import read,save,sha
from .fair_ddpm_objective import COST_FIELDS,BUDGET_FRACTIONS


def prepare(cfg):
    root=Path(cfg['run_dir']);profile=read(cfg['profile_manifest']);events=profile['nonlinear_sites']
    if read(root/'operator-gate.json')['status']!='pass':raise ValueError('authenticated operator gate required')
    from .joint_fss_space import PAIR
    from .operators import Arithmetic
    sys.path.insert(0,str(Path('tools/cipher').resolve()))
    from fixed import softmax as fixed_softmax,enc,Q
    specs=read(cfg['operator_coefficients']);specs['e_pow4']={'kind':'pow4'}
    ops=Arithmetic();attention=sorted(site for site,event in events.items() if event['family']=='softmax')
    allowed=np.ones((5,len(attention),len(PAIR)),bool)
    with np.load(root/'calibration_activations.npz') as observed:
        for i,site in enumerate(attention):
            scores=np.asarray(observed[site],np.float32);width=scores.shape[-1]
            for k,(exp,recip) in enumerate(PAIR):
                if exp=='e_center1':
                    bounded=np.clip(scores,-1,1);p=(1+.5*(bounded-bounded.mean(-1,keepdims=True)))/width
                elif exp=='e_center2':
                    u=scores-scores.mean(-1,keepdims=True);w=1+u+.5*u*u
                    p=w*ops.table(w.mean(-1,keepdims=True),specs[f'r_secant_{width}'])/width
                else:p=ops.softmax(scores,specs,exp,recip)
                fixed=fixed_softmax(enc(scores),recip,exp)/Q
                valid=all(np.isfinite(v).all() and v.min()>=-1e-7 and
                          abs(v.sum(-1)-1).max()<=cfg['max_row_sum_error'] for v in (p,fixed))
                allowed[:,i,k]=valid
    if not allowed.any(-1).all():raise ValueError('a formal attention site has no valid candidate')
    save(cfg['candidate_space_manifest'],dict(allowed=allowed[...,:12].tolist(),
         mask_scope='calibration numerical validity; shared over timesteps',profile_sha256=sha(cfg['profile_manifest'])))
    save(root/'route-check.json',dict(allowed=allowed[...,-2:].tolist(),
         all_allowed=allowed.tolist(),profile_sha256=sha(cfg['profile_manifest'])))
    prices=read(root/'new-prices.json')
    baseline=read(root/'cost-anchor-fssdm.json')['metrics']
    caps=np.asarray([baseline[k]*v for k,v in zip(COST_FIELDS,BUDGET_FRACTIONS)])
    for name,act,att,norm in [('uniform','s_gate',('e_pow4','r_secant'),'g_quadratic'),
                               ('cheap','s_half',('e_center1','r_width'),'g_gain')]:
        policy=[]
        for step in range(5):
            row={}
            for site,event in events.items():
                if event['family']=='silu':row[site]={'silu':act}
                elif event['family']=='groupnorm':row[site]={'norm':norm}
                else:
                    j=attention.index(site);choice=PAIR.index(att)
                    if not allowed[step,j,choice]:
                        choice=int(np.flatnonzero(allowed[step,j])[0])
                    row[site]=dict(zip(('exp','recip'),PAIR[choice]))
                if name=='cheap':
                    dims=event['shape'][1:]
                    if event['family']=='softmax':
                        options=[(dict(zip(('exp','recip'),PAIR[k])),('softmax','-'.join(PAIR[k]),*dims,1))
                                 for k in np.flatnonzero(allowed[step,attention.index(site)])]
                    else:
                        dims=(1,1,*dims) if len(dims)==1 else dims
                        kind='silu' if event['family']=='silu' else 'norm'
                        choices=('s_secant','s_gate','s_even','s_relu','s_half') if kind=='silu' else ('g_gain','g_secant','g_quadratic')
                        options=[({kind:k},('silu' if kind=='silu' else 'norm_affine',k,*dims)) for k in choices]
                    def cost(option):
                        item=prices['|'.join(map(str,option[1]))]
                        return float(np.sum(np.asarray([item[k] for k in COST_FIELDS])/caps))
                    row[site]=min(options,key=cost)[0]
            policy.append(row)
        save(root/f'{name}-policy.json',policy)


def freeze(cfg):
    root=Path(cfg['run_dir']);fair=Path(cfg['fair_run_dir']);fair.mkdir(parents=True,exist_ok=True)
    baseline=read(root/'cost-anchor-fssdm.json');uniform=read(root/'cost-anchor-uniform.json')
    cheap=read(root/'cost-anchor-cheap.json')
    caps={name:baseline['metrics'][name]*ratio for name,ratio in zip(COST_FIELDS,BUDGET_FRACTIONS)}
    feasible=[name for name,record in [('uniform',uniform),('cheap',cheap)]
              if all(record['metrics'][field]<=caps[field] for field in COST_FIELDS)]
    initial_caps=dict(caps);revision=None
    if not feasible:
        save(root/'budget-infeasible.json',dict(status='no_common_measured_witness',budgets=caps,
             baseline=baseline['metrics'],uniform=uniform['metrics'],cheap=cheap['metrics'],architecture_fit_used=False))
        if not (root/'budget.json').exists() and (any(root.glob('search-*/config.json')) or any((root/'ablations').glob('*/search-*/config.json'))):
            raise RuntimeError('cannot revise budgets after architecture fitting has started')
        caps={name:max(caps[name],cheap['metrics'][name]*1.05) for name in COST_FIELDS}
        feasible=['cheap'];revision='initial caps had no joint witness; preregistered 5% margin above measured cheap-policy costs'
    prices=read(root/'new-prices.json')
    events=read(cfg['profile_manifest'])['nonlinear_sites']
    def variable(policy):
        total=np.zeros(len(COST_FIELDS))
        for step in range(5):
            for site,event in events.items():
                fields=event['shape'][1:];family=event['family']
                if family=='softmax':
                    kind='native' if policy is None else '-'.join(policy[step][site][k] for k in ('exp','recip'))
                    key=('softmax',kind,*fields,1)
                else:
                    dims=(1,1,*fields) if len(fields)==1 else fields
                    kind='native' if policy is None else policy[step][site]['silu' if family=='silu' else 'norm']
                    key=('silu' if family=='silu' else 'norm_affine',kind,*dims)
                item=prices['|'.join(map(str,key))]
                total+=np.asarray([item[k] for k in COST_FIELDS])
        return total
    x=np.stack([variable(None),variable(read(root/'uniform-policy.json')),variable(read(root/'cheap-policy.json'))])
    y=np.asarray([[r['metrics'][name] for name in COST_FIELDS] for r in (baseline,uniform,cheap)])
    from scipy.optimize import nnls
    fitted={};loo=[]
    for time_field,volume_field,label in ((0,1,'online'),(3,4,'offline')):
        features=np.c_[x[:,time_field],x[:,volume_field]/2**30]
        for heldout in range(3):
            train=[i for i in range(3) if i!=heldout];a,b=train
            coefficient=nnls((features[b]-features[a])[None,:],np.asarray([y[b,time_field]-y[a,time_field]]))[0]
            predicted=y[a,time_field]+(features[heldout]-features[a])@coefficient
            error=float(abs(predicted-y[heldout,time_field])/max(y[heldout,time_field],1e-12))
            loo.append(dict(resource=COST_FIELDS[time_field],heldout=heldout,predicted=float(predicted),
                            measured=float(y[heldout,time_field]),relative_error=error))
        coefficient=nnls(features[[0,2]]-features[1],y[[0,2],time_field]-y[1,time_field])[0]
        fitted[label]=coefficient.tolist()
    save(fair/'cost-targets.json',dict(prices=prices,uniform_anchor=[uniform['metrics'][name] for name in COST_FIELDS],
         official_fssdm=[baseline['metrics'][name] for name in COST_FIELDS],
         online_time_coefficients=fitted['online'],offline_time_coefficients=fitted['offline'],
         leave_one_anchor_out=loo,
         cost_model='nonnegative time/volume regression of measured operator deltas around a complete uniform anchor'))
    budget=dict(budgets=caps,fractions={name:caps[name]/baseline['metrics'][name] for name in COST_FIELDS},
         witness=feasible[0],anchor_sha256=sha(root/'cost-anchor-fssdm.json'),
         student_s0_sha256=sha(cfg['common_start_checkpoint']),architecture_fit_used=False,
         original_budgets=initial_caps,revision=revision)
    if (root/'budget.json').exists() and read(root/'budget.json')!=budget:
        raise ValueError('frozen budget cannot change')
    save(root/'budget.json',budget)
    from .joint_fss_space import Prices,Space
    space=Space();model=Prices(space,prices,[baseline['metrics'][name] for name in COST_FIELDS])
    policy=read(root/'cheap-policy.json')
    codes=[]
    from .joint_fss_space import CHOICES
    for g,(sites,options) in enumerate(zip(space.sites,CHOICES)):
        values=[]
        for row in policy:
            values.append([options.index((row[s]['exp'],row[s]['recip']) if g==1 else
                                         row[s]['silu' if g==0 else 'norm']) for s in sites])
        codes.append(np.asarray(values,np.int32))
    predicted=model.discrete(codes);actual=np.asarray([cheap['metrics'][name] for name in COST_FIELDS])
    lower=model.anchor+sum(5*d.min(axis=1).sum(axis=0) for d in model.delta)
    errors=abs(predicted-actual)/np.maximum(actual,1e-12)
    save(root/'cost-model-check.json',dict(leave_one_anchor_out=loo,
         mean_relative_error=float(np.mean([r['relative_error'] for r in loo])),
         max_relative_error=float(max(r['relative_error'] for r in loo)),
         fitted_policy='cheap',predicted=predicted.tolist(),measured=actual.tolist(),
         fitted_relative_error=errors.tolist(),
         independent_resource_lower_bounds=dict(zip(COST_FIELDS,lower.tolist())),
         lower_bound_scope='separate resource minima are necessary conditions, not a common feasible architecture',
         timing_proxy_reliable=bool(max(r['relative_error'] for r in loo)<=.20),
         budget_acceptance='only complete measured requests decide feasibility'))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','freeze']);p.add_argument('--config',type=Path,required=True)
    a=p.parse_args();os.environ['FDM_CONFIG']=str(a.config.resolve());cfg=config(a.config)
    (prepare if a.action=='prepare' else freeze)(cfg)


if __name__=='__main__':main()
