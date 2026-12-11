"""Lossless overflow storage over the user's authenticated SSH scratch tunnel."""
import hashlib
import io
import json
import math
from pathlib import Path
import queue
from types import SimpleNamespace
import urllib.request
import uuid

from paired_storage import PairedStorage
from key_storage import BLOCK


class ColdChunk:
    parent=Path('/ssh-scratch')
    def __init__(self,config,name):self.config,self.name,self.size=config,name,0
    def request(self,method,data=None):
        request=urllib.request.Request(self.config['url']+'/'+self.name,data=data,method=method,
                 headers={'Authorization':'Bearer '+self.config['token']})
        return urllib.request.urlopen(request,timeout=600)
    def open(self,mode):
        if mode=='rb':
            with self.request('GET') as response:data=response.read()
            if len(data)!=self.size:raise OSError('short SSH scratch chunk')
            return io.BytesIO(data)
        chunk=self
        class Writer(io.BytesIO):
            def close(self):
                if not self.closed:
                    raw=self.getvalue();chunk.size=len(raw)
                    with chunk.request('PUT',raw) as response:
                        if response.status!=201:raise OSError('scratch upload not committed')
                super().close()
        return Writer()
    def stat(self):return SimpleNamespace(st_size=self.size)
    def unlink(self,missing_ok=True):
        with self.request('DELETE'):pass


class BridgePairedStorage(PairedStorage):
    def __init__(self,work,offset,config):
        super().__init__(work,offset)
        self.bridge=json.loads(Path(config).read_text())
        self.session=uuid.uuid4().hex
        self.cold=[]
        # Bound the producer while retaining enough room for the one-sided model
        # input prefix and the largest tensor message. No disk-spill backlog.
        # Packed comparison keys are sent one endpoint at a time. Formal CIFAR
        # tensors can produce several GiB in one send, so each side needs 8 GiB
        # of headroom beyond the model prefix before applying backpressure.
        self.q=[queue.Queue(maxsize=math.ceil(offset/BLOCK)+4096) for _ in range(2)]
    def allocate(self,role):
        try:return super().allocate(role)
        except OSError as error:
            if 'local volumes lack room' not in str(error):raise
            chunk=ColdChunk(self.bridge,f'{self.session}-{len(self.cold):05d}.lz4blk')
            self.cold.append(chunk);self.chunks[role].append(chunk)
            return chunk.open('wb')
    def capture(self,role):
        digest=hashlib.sha256();total=0;prefix=self.offset if role==0 else 0
        def put(value):
            while not self.cancelled.is_set():
                try:self.q[role].put(value,timeout=.5);return
                except queue.Full:pass
        try:
            with self.pipes[role].open('rb') as source:
                while not self.cancelled.is_set():
                    count=min(BLOCK,prefix) if prefix else BLOCK
                    data=source.read(count)
                    if not data:break
                    digest.update(data);total+=len(data);prefix=max(0,prefix-len(data));put(data)
        finally:
            self.receipts[role].update(logical_B=total,sha256=digest.hexdigest());put(None)
    def pack(self):
        super().pack()
        for receipt in self.receipts:
            receipt['archive_ssh_scratch_B']=sum(chunk.size for chunk in self.cold)
            receipt['scratch_transport']='authenticated SSH reverse tunnel to owner workstation'
