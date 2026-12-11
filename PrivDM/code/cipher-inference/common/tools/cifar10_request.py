"""Checkpoint-bound, full five-step authenticated RGB request and cost receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0,str(ROOT))
from secure_diff_nas.cli import config
from secure_diff_nas.io import read,save,sha


def measure(cfg,checkpoint,policy,rep):
    from cifar10_capacity import execute,payload_hashes
    checkpoint=Path(checkpoint)
    signature=dict(checkpoint_sha256=sha(checkpoint),policy=policy,seed=20260304+rep)
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    work=Path(cfg['run_dir'])/'secure'/'requests'/key
    cfg={**cfg,'_request_checkpoint':str(checkpoint),'_request_seed':20260304+rep,
         '_request_label':rep%10,'_request_policy':policy,'_request_work':str(work),
         '_request_binary':str(ROOT/'build/cipher-cifar10-candidates/benchmark-fdm')}
    complete=work/'complete.json'
    result=read(complete) if complete.exists() else execute(cfg,5)
    from secure_diff_nas.cifar10_receipts import validate_record
    validate_record(cfg,result,5)
    if result.get('payload_sha256')!=payload_hashes(work) or result.get('binary_sha256')!=sha(cfg['_request_binary']):
        raise ValueError('request payload or executable changed')
    if result.get('status')!='pass' or result.get('q24_full_output_equal') is not True:
        raise ValueError('full request failed correctness gate')
    counters=[]
    for party in ('server','client'):
        matches=re.findall(r'^\[PROFILE_TIMER_TABLE\] network_total,[^,]+,[^,]+,(\d+)\s*$',
                           (work/(party+'.log')).read_text(),re.M)
        if len(matches)!=1:raise ValueError('missing endpoint counter')
        counters.append(int(matches[0]))
    if counters[0]!=counters[1]:raise ValueError('endpoint counter mismatch')
    fields=dict(online_s=result['client']['wall_ms']/1000,
                comm_B=result['server']['tx']+result['client']['tx'],endpoint_calls=counters[0],
                offline_s=result['offline_s'],key_B=result['key_server_B']+result['key_client_B'])
    record=dict(rep=rep,metrics=fields,request=result,signature=signature)
    save(work/'cost.json',record)
    return record


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--policy',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    os.environ['FDM_CONFIG']=str(a.config.resolve());cfg=config(a.config)
    policy=read(a.policy) if a.policy else None
    repetitions=int(cfg.get('secure_repetitions',3))
    if repetitions<1:raise ValueError('secure_repetitions must be positive')
    records=[measure(cfg,a.checkpoint,policy,rep) for rep in range(repetitions)]
    import numpy as np
    save(a.output,dict(checkpoint=str(a.checkpoint),checkpoint_sha256=sha(a.checkpoint),
         metrics={name:float(np.median([r['metrics'][name] for r in records])) for name in records[0]['metrics']},
         requests=records,repetitions=repetitions,
         aggregation='single_observation' if repetitions==1 else 'median',all_outputs_q24_equal=True))


if __name__=='__main__':main()
