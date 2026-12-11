"""Resumable M5--M7 execution; no official test access before every selection is frozen."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from .cli import config
from .io import read,save,sha,table

MODES=('full','uniform','location','timestep')
SEEDS=(3342,3343,3344)
FIELDS=('online_s','comm_B','endpoint_calls','offline_s','key_B')
ROOT=Path(__file__).resolve().parents[1]
COMPILER_FLAGS=('--xla_gpu_enable_triton_gemm=false '
                '--xla_gpu_triton_gemm_any=false '
                '--xla_gpu_experimental_enable_triton_heroless_priority_fusion=false')
RESUMABLE_PLAINTEXT_MODULES={'secure_diff_nas.cifar10_search','secure_diff_nas.joint_fss_train',
                            'secure_diff_nas.joint_fss_evaluate','secure_diff_nas.cifar10_pilot'}


def q24_reference_enabled(cfg):
    enabled=cfg.get('q24_reference_evaluation',True)
    if not isinstance(enabled,bool):raise ValueError('q24_reference_evaluation must be a boolean')
    return enabled


def collect_q24_evidence(cfg,checkpoints):
    """A cancelled batch experiment has no quality evidence, rather than zero error."""
    if not q24_reference_enabled(cfg):return {}
    root=Path(cfg['run_dir']);evidence={}
    for key,digest in checkpoints.items():
        work=root/'evaluation/q24'/key;q24=read(work/'quality.json')
        if (q24['numerical']['count']!=10000 or q24['numerical']['checkpoint_sha256']!=digest
            or q24['numerical']['archive_sha256']!=sha(work/'images.npz')
            or q24['q24']['images_sha256']!=sha(work/'images.npz')
            or q24['floating']['images_sha256']!=sha(work/'float-images.npz')
            or q24['q24']['n']!=10000 or q24['floating']['n']!=10000):
            raise ValueError('incomplete Q24 evidence: '+key)
        evidence[key]=q24
    return evidence


def final_figures(cfg):
    return ('resources','pareto','distribution')+(('q24',) if q24_reference_enabled(cfg) else ())


def transient_cuda_failure(args,message):
    values=list(map(str,args))
    return (len(values)>=2 and values[0]=='-m' and values[1] in RESUMABLE_PLAINTEXT_MODULES
            and ('CUDA_ERROR_ILLEGAL_ADDRESS' in message or
                 'the function failed to launch on the GPU' in message)
            and not any(value in message for value in ('LLVM ERROR','FloatingPointError','ValueError: Changed')))


class Campaign:
    def __init__(self,cfg,metrics_python):
        self.cfg=cfg;self.out=Path(cfg['run_dir']);self.metrics_python=str(metrics_python)
        self.seeds=tuple(cfg.get('formal_training_seeds',SEEDS))
        self.excluded_gpus={int(value) for value in os.environ.get('FDM_EXCLUDE_GPUS','').split(',') if value.strip()}
        self.logs=self.out/'pipeline'/'logs';self.logs.mkdir(parents=True,exist_ok=True)
        self.environment=dict(os.environ,XLA_PYTHON_CLIENT_PREALLOCATE='false',
                              OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        # JAX 0.6.2 Triton lowering aborts on timestep-only shared architecture gradients.
        # Apply one compiler policy to every campaign subprocess; mathematical settings stay fixed.
        self.environment['XLA_FLAGS']=(os.environ.get('XLA_FLAGS','')+' '+COMPILER_FLAGS).strip()

    def command(self,name,args,gpu=None,metrics=False,extra=None):
        env={**self.environment,**(extra or {})}
        if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
        command=[self.metrics_python if metrics else sys.executable,*map(str,args)]
        path=self.logs/(name+'.log')
        for attempt in range(3):
            with path.open('a') as log:
                log.write('\n'+time.strftime('%FT%T%z')+' '+repr(command)+'\n')
                log.write(f'attempt={attempt+1} gpu={env.get("CUDA_VISIBLE_DEVICES","default")} XLA_FLAGS='
                          +env.get('XLA_FLAGS','')+'\n');log.flush()
                offset=log.tell()
                result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode==0:return
            with path.open('rb') as log:
                log.seek(offset);message=log.read()[-131072:].decode('utf-8',errors='replace')
            if attempt==2 or not transient_cuda_failure(args,message):
                raise RuntimeError(f'{name} exited {result.returncode}; see {path}')
            save(self.out/'pipeline/retries'/f'{name}-{attempt+1}.json',dict(
                 name=name,failed_attempt=attempt+1,exit_code=result.returncode,gpu=gpu,
                 reason='CUDA runtime failure; retry same resumable plaintext job in fresh process',
                 settings_unchanged=True,log=str(path),updated=time.strftime('%FT%T%z')))
            time.sleep(5)

    def jobs(self,jobs):
        """One process per idle GPU; checkpoints make rerunning this driver safe."""
        pending=list(jobs);active={};occupied=set();failures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            while pending or active:
                for future,(gpu,name) in list(active.items()):
                    if future.done():
                        try:future.result()
                        except Exception as error:failures.append(dict(name=name,error=str(error)))
                        occupied.remove(gpu);del active[future]
                text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used',
                                              '--format=csv,noheader,nounits'],text=True)
                free=[int(row.split(',')[0]) for row in text.splitlines()
                      if int(row.split(',')[1])<500 and int(row.split(',')[0]) not in occupied|self.excluded_gpus]
                for gpu in free:
                    if not pending or len(active)>=4:break
                    name,args,metrics,extra=pending.pop(0);occupied.add(gpu)
                    future=executor.submit(self.command,name,args,gpu,metrics,extra)
                    active[future]=(gpu,name)
                save(self.out/'pipeline'/'campaign-status.json',dict(
                     active=[dict(gpu=g,name=n) for g,n in active.values()],pending=[j[0] for j in pending],
                     failures=failures,status='running' if pending or active else 'failed' if failures else 'complete',
                     updated=time.strftime('%FT%T%z')))
                if pending or active:time.sleep(10)
        if failures:raise RuntimeError('Required jobs failed; independent jobs were allowed to finish: '+repr(failures))

    def search(self):
        self.command('quality-reference',['-m','secure_diff_nas.cifar10_search','reference'],gpu='')
        for updates in (160,2000):
            jobs=[]
            for mode in MODES:
                if mode=='uniform':continue  # Uniform-best enumerates the finite shared library below.
                for rank in range(len(self.cfg.get('search_seeds',(52901,52902,52903,52904)))):
                    base=self.out if mode=='full' else self.out/'ablations'/mode
                    folder=base/(f'search-{rank}' if updates==2000 else f'search-smoke-{rank}')
                    marker=folder/('result.json' if updates==2000 else 'complete.json')
                    if not marker.exists():jobs.append((f'{mode}-search-{rank}-{updates}',
                         ['-m','secure_diff_nas.cifar10_search','search','--rank',rank],False,
                         dict(FDM_SEARCH_SHARING=mode,FDM_SEARCH_UPDATES=str(updates))))
            self.jobs(jobs)

    def roster(self):
        architectures={};groups={}
        for mode in MODES:
            base=self.out if mode=='full' else self.out/'ablations'/mode
            keys=[]
            if mode=='uniform':
                from itertools import product
                from .joint_fss_space import Space,CHOICES
                space=Space();candidates=[]
                for values in product(*[range(len(options)) for options in CHOICES]):
                    codes=[np.full(valid.shape[:2],value,np.int32).tolist() for value,valid in zip(values,space.valid)]
                    try:space.validate(codes)
                    except ValueError:continue
                    candidates.append(codes)
            else:
                candidates=[]
                for rank in range(len(self.cfg.get('search_seeds',(52901,52902,52903,52904)))):
                    entry=read(base/f'search-{rank}/result.json')
                    if entry['source_sha256']!=sha(self.cfg['common_start_checkpoint']):raise ValueError('search source changed')
                    candidates.extend([row['codes'] for row in entry.get('candidate_checkpoints',[])] or [entry['codes']])
            for codes in candidates:
                key=hashlib.sha256(b''.join(np.asarray(c,np.uint8).tobytes() for c in codes)).hexdigest()[:20]
                if key in architectures and architectures[key]!=codes:raise ValueError('route digest collision')
                architectures[key]=codes
                if key not in keys:keys.append(key)
            groups[mode]=keys
        result=dict(keys=list(architectures),architectures=architectures,groups=groups)
        path=self.out/'roster.json'
        if path.exists() and read(path)!=result:raise ValueError('candidate roster changed')
        save(path,result)
        return result

    def secure(self,name,checkpoint,codes,destination):
        policy=None
        if codes is not None:
            from .joint_fss_space import Space
            policy=self.out/'secure'/'policies'/(name+'.json');save(policy,Space().policies(codes))
        args=['tools/cipher/cifar10_request.py','--config',os.environ['FDM_CONFIG'],
              '--checkpoint',checkpoint,'--output',destination]
        if policy:args+=['--policy',policy]
        self.command('secure-'+name,args,gpu='')

    def select(self,roster):
        self.jobs([(f'pilot-{key}',['-m','secure_diff_nas.joint_fss_train','pilot',key],False,{})
                   for key in roster['keys'] if not (self.out/'pilots'/key/'complete.json').exists()])
        for action,metrics,marker in [('val-images',False,'generated.json'),('val-score',True,'mean.json')]:
            self.jobs([(action+'-'+key,['-m','secure_diff_nas.joint_fss_evaluate',action,key],metrics,{})
                       for key in roster['keys'] if not (self.out/'evaluation/selection_holdout'/key/marker).exists()])
        measured_keys=set(roster['keys'])
        keep=int(self.cfg.get('uniform_secure_keep',len(roster['groups']['uniform'])))
        if keep<len(roster['groups']['uniform']):
            from .joint_fss_space import Prices,Space
            space=Space();baseline=read(self.out/'cost-anchor-fssdm.json')['metrics']
            prices=Prices(space,read(self.out/'new-prices.json'),[baseline[field] for field in FIELDS])
            caps=np.asarray([read(self.out/'budget.json')['budgets'][field] for field in FIELDS])
            screening=[]
            for key in roster['groups']['uniform']:
                predicted=prices.discrete([np.asarray(c) for c in roster['architectures'][key]])
                fid=read(self.out/'evaluation/selection_holdout'/key/'mean.json')['metrics']['fid_std']
                overrun=float(np.maximum(predicted/caps-1,0).max())
                screening.append(dict(key=key,validation_fid=fid,predicted=predicted.tolist(),predicted_overrun=overrun))
            screening.sort(key=lambda row:(row['predicted_overrun']>0,row['predicted_overrun'],row['validation_fid'],row['key']))
            chosen={row['key'] for row in screening[:keep]}
            # Candidates shared with another strategy still receive its real measurement.
            other={key for mode,keys in roster['groups'].items() if mode!='uniform' for key in keys}
            measured_keys=other|chosen
            save(self.out/'uniform-screening.json',dict(policy='validation-quality-and-predicted-budget-top-k',
                 keep=keep,selected=sorted(chosen),candidates=screening,label='Uniform-screened',
                 scope='best measured after screening; not exhaustive secure validation'))
        for key in sorted(measured_keys):
            entry=read(self.out/'pilots'/key/'complete.json')
            self.secure('pilot-'+key,entry['checkpoint'],entry['codes'],self.out/'secure'/('pilot-'+key+'.json'))
        caps=read(self.out/'budget.json')['budgets']
        for mode,keys in roster['groups'].items():
            rows=[]
            for key in keys:
                if key not in measured_keys:continue
                q=read(self.out/'evaluation/selection_holdout'/key/'mean.json')
                c=read(self.out/'secure'/('pilot-'+key+'.json'))
                if q['checkpoint_sha256']!=c['checkpoint_sha256']:raise ValueError('pilot quality/cost checkpoint mismatch')
                metrics=c['metrics'];rows.append(dict(key=key,validation_fid=q['metrics']['fid_std'],
                       feasible=all(metrics[k]<=caps[k] for k in FIELDS),**metrics))
            eligible=[r for r in rows if r['feasible']]
            best=min(eligible,key=lambda r:(r['validation_fid'],r['key'])) if eligible else None
            folder=self.out if mode=='full' else self.out/'ablations'/mode
            result=dict(feasible=bool(best),key=best and best['key'],codes=best and roster['architectures'][best['key']],
                        budgets=caps,candidates=rows,pilot_updates=600,official_test_used=False,
                        checkpoint=sha(self.cfg['common_start_checkpoint']),sharing=mode,
                        stage='measured five-budget feasibility then minimum held-out FID')
            if (folder/'selection.json').exists() and read(folder/'selection.json')!=result:
                raise ValueError('selection changed after freezing')
            save(folder/'selection.json',result);table(folder/'candidates.csv',rows)

    def retrain(self):
        arms=['official']
        if read(self.out/'selection.json')['feasible']:arms.append('selected')
        for arm in MODES[1:]:
            if read(self.out/'ablations'/arm/'selection.json')['feasible']:arms.append(arm)
        jobs=[]
        for arm in arms:
            for seed in self.seeds:
                if (self.out/f'{arm}-{seed}/complete.json').exists():continue
                args=['-m','secure_diff_nas.joint_fss_train','official' if arm=='official' else 'selected',seed]
                if arm not in ('official','selected'):args+=['--arm',arm]
                jobs.append((f'retrain-{arm}-{seed}',args,False,{}))
        self.jobs(jobs)
        keys=[f'{arm}-{seed}' for arm in arms for seed in self.seeds]
        for action,metrics in [('images',False),('score',True)]:
            self.jobs([(f'pilot-{action}-{key}',['-m','secure_diff_nas.cifar10_pilot',action,'--key',key],metrics,{})
                       for key in keys if not (self.out/'evaluation/pilot'/key/'curve.json').exists()])
        self.command('freeze-test',['-m','secure_diff_nas.joint_fss_evaluate','freeze-test'],gpu='')
        return arms

    def evaluate(self,arms):
        keys=[f'{arm}-{seed}' for arm in arms for seed in self.seeds]
        for action,metrics,marker in [('test-images',False,'generated.json'),('test-score',True,'mean.json')]:
            self.jobs([(action+'-'+key,['-m','secure_diff_nas.joint_fss_evaluate',action,key],metrics,{})
                       for key in keys if not (self.out/'evaluation/test'/key/marker).exists()])
        for arm in arms:
            entry=read(self.out/f'{arm}-3342/complete.json')
            self.secure(arm,entry['checkpoint'],entry['codes'],self.out/'secure'/(arm+'.json'))
        if not q24_reference_enabled(self.cfg):
            save(self.out/'evaluation/q24/stage.json',dict(
                 status='cancelled_by_user',images_per_checkpoint=0,
                 reason=self.cfg.get('q24_reference_cancellation_reason','User cancelled bulk Q24 reference evaluation'),
                 authenticated_output_checks_retained=True,updated=time.strftime('%FT%T%z')))
            return
        # Full independent integer reference, once for every formal checkpoint.
        for key in keys:
            self.command('q24-'+key,['-m','secure_diff_nas.cifar10_q24','generate','--key',key],gpu='',
                         extra=dict(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
        self.jobs([('q24-score-'+key,['-m','secure_diff_nas.cifar10_q24','score','--key',key],True,{})
                   for key in keys if not (self.out/'evaluation/q24'/key/'quality.json').exists()])


def report(cfg):
    from .cifar10_frozen import validate_manifest
    from .cifar10_receipts import validate_record
    root=Path(cfg['run_dir']);gate=validate_manifest(root/'test-ready.json');rows=[];quality={};costs={};comparisons={}
    sys.path.insert(0,str(ROOT/'tools/cipher'))
    from run_case import parse_measure
    from .joint_fss_space import Space
    from scipy.stats import t as student_t
    seeds=tuple(cfg.get('formal_training_seeds',SEEDS))
    sampling_seeds=tuple(cfg.get('final_seeds',(8341,8342,8343)))
    repetitions=int(cfg.get('secure_repetitions',3))
    q24_evidence=collect_q24_evidence(cfg,gate['checkpoints'])
    for arm in gate['arms']:
        for seed in seeds:
            entry=read(root/f'evaluation/test/{arm}-{seed}/mean.json')
            key=f'{arm}-{seed}'
            if entry['checkpoint_sha256']!=gate['checkpoints'][key] or entry['n']!=50000 or tuple(entry['seeds'])!=sampling_seeds:
                raise ValueError('invalid final quality summary: '+key)
            if len(entry['individual'])!=len(sampling_seeds):raise ValueError('configured sampling metric records required')
            for sampling,value in zip(entry['seeds'],entry['individual']):
                if value['n']!=50000 or value['images_sha256']!=sha(root/f'evaluation/test/{key}/seed-{sampling}.npz'):
                    raise ValueError('final images do not match metric evidence')
                if value!=read(root/f'evaluation/test/{key}/seed-{sampling}.metrics.json'):
                    raise ValueError('sampling metric record changed')
            derived={field:float(np.mean([value[field] for value in entry['individual']]))
                     for field in ('fid_std','class_acc','kid')}
            if derived!=entry['metrics']:raise ValueError('quality means differ from individual metrics')
            rows.append(dict(arm=arm,seed=seed,**entry['metrics']))
        quality[arm]={field:float(np.mean([r[field] for r in rows if r['arm']==arm]))
                      for field in ('fid_std','class_acc','kid')}
        summary=read(root/'secure'/(arm+'.json'));meta=read(root/f'{arm}-3342/complete.json')
        policy=None if meta['codes'] is None else Space().policies(meta['codes'])
        if summary['checkpoint_sha256']!=gate['checkpoints'][f'{arm}-3342'] or len(summary['requests'])!=repetitions:
            raise ValueError('final secure cost checkpoint/repetition mismatch')
        for rep,record in enumerate(summary['requests']):
            result=record['request'];work=Path(result['path'])
            if read(work/'complete.json')!=result:raise ValueError('secure receipt changed')
            validate_record(dict(cfg,_request_binary=str(ROOT/'build/cipher-cifar10-candidates/benchmark-fdm')),result,5)
            if record['signature']!=dict(checkpoint_sha256=sha(meta['checkpoint']),policy=policy,seed=20260304+rep):
                raise ValueError('wrong secure request policy/seed')
            fixture=read(work/'fixture.json')
            if (fixture['checkpoint_sha256']!=sha(meta['checkpoint']) or fixture['noise_seed']!=20260304+rep or
                fixture['class_label']!=rep%10):raise ValueError('request fixture differs from selected case')
            sites=sorted(read(cfg['profile_manifest'])['nonlinear_sites']);expected_lines=['5']
            for step,timestep in enumerate(cfg['student_timesteps']):
                expected_lines.append(f'{timestep} {len(sites)}')
                for site in sites:
                    local=dict(silu='native',exp='native',recip='native',norm='native')
                    if policy is not None:local.update(policy[step][site])
                    expected_lines.append(' '.join([site,*[local[field] for field in ('silu','exp','recip','norm')]]))
            if (work/'site-policy-steps.txt').read_text().splitlines()!=expected_lines:
                raise ValueError('actual secure circuit differs from selected policy')
            if any(parse_measure(work/(party+'.log'),'request')!=result[party] for party in ('server','client')):
                raise ValueError('secure timing/communication logs differ from receipt')
            calls=[]
            for party in ('server','client'):
                matches=re.findall(r'^\[PROFILE_TIMER_TABLE\] network_total,[^,]+,[^,]+,(\d+)\s*$',
                                   (work/(party+'.log')).read_text(),re.M)
                if len(matches)!=1:raise ValueError('missing endpoint count')
                calls.append(int(matches[0]))
            if calls[0]!=calls[1]:raise ValueError('endpoint count mismatch')
            measured=dict(online_s=result['client']['wall_ms']/1000,
                 comm_B=result['server']['tx']+result['client']['tx'],endpoint_calls=calls[0],
                 offline_s=result['offline_s'],key_B=sum(item['logical_B'] for item in result['key_streams']))
            if measured!=record['metrics']:raise ValueError('resource metrics differ from verified request evidence')
        for field in FIELDS:
            median=float(np.median([record['metrics'][field] for record in summary['requests']]))
            if median!=summary['metrics'][field]:raise ValueError('secure resource median changed')
        costs[arm]=summary['metrics']
    for arm in gate['arms']:
        if arm=='official':continue
        comparison={}
        for field,margin,upper in [('fid_std',1.,True),('class_acc',-.02,False)]:
            paired=np.asarray([next(r[field] for r in rows if r['arm']==arm and r['seed']==s)-
                               next(r[field] for r in rows if r['arm']=='official' and r['seed']==s) for s in seeds])
            width=float(student_t.ppf(.9,len(seeds)-1)*paired.std(ddof=1)/np.sqrt(len(seeds))) if len(seeds)>1 else None
            bound=float(paired.mean()+(width if upper else -width)) if width is not None else None
            comparison[field]=dict(paired_differences=paired.tolist(),mean_difference=float(paired.mean()),
                 one_sided_90pct_bound=bound,margin=margin,
                 passed=bool(bound<margin if upper else bound>margin) if bound is not None else None,
                 evidence='paired_seed_interval' if bound is not None else 'single_run_descriptive_only')
        base=quality['official']['kid'];comparison['kid']=dict(increase=quality[arm]['kid']-base,
             tolerance=.1*abs(base),passed=bool(quality[arm]['kid']-base<=.1*abs(base)))
        comparison['resource_feasible']=all(costs[arm][field]<=read(root/'budget.json')['budgets'][field] for field in FIELDS)
        comparisons[arm]=comparison
    table(root/'test-results.csv',rows)
    report=dict(completed=time.strftime('%FT%T%z'),final_quality=quality,final_secure_costs=costs,
         comparisons=comparisons,training_seeds=seeds,test_sampling_seeds=sampling_seeds,
         evaluation_protocol=cfg.get('evaluation_protocol','multi_seed'),
         uniform_baseline_label='Uniform-screened' if (root/'uniform-screening.json').exists() else 'Uniform-best',
         budget_registration=read(root/'budget.json'),
         original_budget_met={arm:all(costs[arm][field]<=read(root/'budget.json')['original_budgets'][field] for field in FIELDS)
                              for arm in gate['arms']},
         resource_reductions={arm:{field:1-costs[arm][field]/costs['official'][field] for field in FIELDS}
                              for arm in gate['arms'] if arm!='official'},
         secure_training_seed=3342,
         numerical_scope=(f'full Q24 reference for 10000 images per formal checkpoint; {repetitions} authenticated requests per arm'
              if q24_reference_enabled(cfg) else
              f'{repetitions} authenticated five-step requests per arm, each with all 3072 outputs checked against Q24; no bulk float/Q24 quality evaluation'),
         q24=q24_evidence,
         q24_evaluation=dict(status='completed' if q24_reference_enabled(cfg) else 'cancelled_by_user',
              images_per_checkpoint=10000 if q24_reference_enabled(cfg) else 0,
              reason=None if q24_reference_enabled(cfg) else cfg.get('q24_reference_cancellation_reason','User cancelled bulk Q24 reference evaluation')),
         selection_feasible=read(root/'selection.json')['feasible'])
    save(root/'report.json',report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--metrics-python',type=Path,required=True);p.add_argument('--report-only',action='store_true')
    a=p.parse_args();os.environ['FDM_CONFIG']=str(a.config.resolve());cfg=config(a.config)
    if not a.report_only:
        c=Campaign(cfg,a.metrics_python);c.search();roster=c.roster();c.select(roster)
        arms=c.retrain();c.evaluate(arms)
    report(cfg)
    c=Campaign(cfg,a.metrics_python)
    for figure in final_figures(cfg):
        c.command('plot-'+figure,['-m','secure_diff_nas.cifar10_plot_'+figure],metrics=True,gpu='')
    save(Path(cfg['run_dir'])/'figures/review-pending.json',dict(status='rendered artifacts require visual inspection and fresh review',
         source='paper-figure skill render-then-verify; generated figures are not automatically marked publication-ready'))
    save(Path(cfg['run_dir'])/'pipeline/campaign-complete.json',dict(status='completed',report_sha256=sha(Path(cfg['run_dir'])/'report.json')))


if __name__=='__main__':main()
