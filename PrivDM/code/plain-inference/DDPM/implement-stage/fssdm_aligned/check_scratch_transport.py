"""Validate one full-size archive block over the repaired SSH scratch channel."""
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.request
import uuid

ROOT=Path(__file__).resolve().parents[2]
cfg=json.loads((ROOT/'results/cifar10_joint_fss_v1/secure/key-bridge.json').read_text())
name='transport-check-'+uuid.uuid4().hex+'.lz4blk'
url=cfg['url']+'/'+name
headers={'Authorization':'Bearer '+cfg['token']}
block=os.urandom(16<<20)
data=block*32
expected=hashlib.sha256(data).hexdigest();size=len(data)
receipt=dict(bytes=size,sha256=expected,transport='SSH AES128-CTR with HMAC-SHA256-ETM',operations=[])
created=False
try:
    start=time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(url,data=data,method='PUT',headers=headers),timeout=600) as response:
        if response.status!=201:raise OSError('scratch write not committed')
        created=True
    receipt['operations'].append(dict(method='PUT',elapsed_s=time.monotonic()-start))
    print('PUT full 512 MiB block completed',flush=True)
    del data
    start=time.monotonic();digest=hashlib.sha256();actual=0
    with urllib.request.urlopen(urllib.request.Request(url,method='GET',headers=headers),timeout=600) as response:
        while True:
            part=response.read(2<<20)
            if not part:break
            digest.update(part);actual+=len(part)
    if actual!=size or digest.hexdigest()!=expected:raise OSError('scratch full-block readback differs')
    receipt['operations'].append(dict(method='GET',elapsed_s=time.monotonic()-start))
    receipt['verified']=True
finally:
    if created:
        with urllib.request.urlopen(urllib.request.Request(url,method='DELETE',headers=headers),timeout=60) as response:
            if response.status!=204:raise OSError('scratch test cleanup failed')
if not receipt.get('verified'):raise OSError('scratch roundtrip not verified')
path=ROOT/'results/fssdm_aligned_v1/scratch-transport-repair-20261205.json'
path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
