"""Authenticated CIFAR operator correctness gate on every formal tensor shape."""
import os
from pathlib import Path
import sys
from itertools import product
from statistics import median
import re

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0,str(ROOT))
from secure_diff_nas.cli import config
from secure_diff_nas.io import read,save,sha


def main():
    cfg=config(Path(os.environ['FDM_CONFIG']))
    root=Path(cfg['run_dir'])
    os.environ['FDM_CIPHER_RESULTS']=str((root/'operator-runs').resolve())
    os.environ['FDM_CIPHER_BINARY']=str((ROOT/'build/cipher-cifar10-candidates/benchmark-fdm').resolve())
    binary_digest=sha(os.environ['FDM_CIPHER_BINARY'])
    from run_case import run
    events=read(cfg['profile_manifest'])['nonlinear_sites']
    acts=('s_secant','s_gate','s_even','s_relu','s_half','native')
    attention=[f'{e}-{r}' for e,r in product(('e_secant','e_bucket','e_cubic','e_pow4'),('r_secant','r_bucket','r_residual'))]
    attention+=['e_center1-r_width','e_center2-r_meansec']
    attention+=['native']
    jobs=set()
    for event in events.values():
        dims=event['shape'][1:];family=event['family']
        if family=='softmax':
            jobs.update(('softmax',v,*dims,1,dims[-1]) for v in attention)
        else:
            h,w,c=(1,1,*dims) if len(dims)==1 else dims
            variants=acts if family=='silu' else ('g_gain','g_secant','g_quadratic','native')
            jobs.update(('silu' if family=='silu' else 'norm_affine',v,h,w,c,1) for v in variants)
    rows=[];prices={}
    for index,(op,variant,h,w,c,cols) in enumerate(sorted(jobs)):
        measurements=[]
        for rep in range(int(cfg.get('operator_repetitions',3))):
            result=run((op,variant,h,w,c,cols,1,rep),'cifar10-correctness-'+binary_digest[:12],43369)
            if result.get('binary_sha256')!=sha(os.environ['FDM_CIPHER_BINARY']):
                raise ValueError('operator receipt belongs to a different executable')
            if result.get('status')!='complete' or result.get('q24_equal') is not True:
                raise RuntimeError(f'CIFAR operator gate failed: {op} {variant} {(h,w,c)}: {result.get("error",result.get("max_abs_lsb"))}')
            calls=[]
            for side in ('server','client'):
                log=(root/'operator-runs'/result['path']/(side+'.log')).read_text()
                match=re.findall(r'^FDM_ENDPOINT operator sent=(\d+) received=(\d+)\s*$',log,re.M)
                if len(match)!=1:raise ValueError('missing operator endpoint counts')
                calls.append(tuple(map(int,match[0])))
            if calls[0]!=calls[1][::-1]:raise ValueError('operator endpoint counts differ')
            measurements.append(dict(online_s=result['latency_ms']/1000,comm_B=result['comm_B'],
               endpoint_calls=sum(calls[0]),offline_s=result['offline_s'],
               key_B=result['key_server_B']+result['key_client_B'],receipt=result['path'],rep=rep))
            rows.append(result)
        key='|'.join(map(str,(op,variant,h,w,c)))
        prices[key]={name:median(v[name] for v in measurements) for name in
                     ('online_s','comm_B','endpoint_calls','offline_s','key_B')}
        prices[key]['runs']=measurements
        save(root/'new-prices.json',prices)
        save(root/'operator-gate-progress.json',dict(completed=index+1,total=len(jobs)))
    save(root/'operator-gate.json',dict(status='pass',cases=len(rows),requests=rows))


if __name__=='__main__':main()
