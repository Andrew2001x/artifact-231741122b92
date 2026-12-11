"""Lossless paired archive for the dealer's two local byte streams.

Only the trusted benchmark supervisor opens the archive. Each online role is fed
its own original stream and both SHA-256 receipts must match the offline writer.
"""
import hashlib
from pathlib import Path
import queue
import struct
import tempfile
import threading

import numpy as np

from key_storage import KeyStorage, LZ4, BLOCK, CHUNK

HEADER=struct.Struct("<IIIIB")


def xor_bytes(a,b):
    return np.bitwise_xor(np.frombuffer(a,np.uint8),np.frombuffer(b,np.uint8)).tobytes()


class PairedStorage(KeyStorage):
    def __init__(self,work,offset):
        super().__init__(work)
        self.offset=offset
        self.q=[queue.Queue(),queue.Queue()]
        self.temporary=set()
        self.backlog_lock=threading.Lock()
        self.physical_bytes=0
        self.volume_bytes={}

    def capture(self,role):
        h=hashlib.sha256()
        total=0
        prefix=self.offset if role==0 else 0
        try:
            with self.pipes[role].open("rb") as src:
                while not self.cancelled.is_set():
                    n=min(BLOCK,prefix) if prefix else BLOCK
                    data=src.read(n)
                    if not data: break
                    h.update(data)
                    total+=len(data)
                    prefix=max(0,prefix-len(data))
                    # A large one-sided write cannot block the other pipe. Spill any
                    # temporary backlog beyond 64 MiB into the attempt's private folder.
                    if self.q[role].qsize()>=32:
                        with tempfile.NamedTemporaryFile(dir=self.locations[0],delete=False) as f:
                            f.write(data)
                        name=Path(f.name)
                        with self.backlog_lock: self.temporary.add(name)
                        self.q[role].put(name)
                    else: self.q[role].put(data)
        finally:
            self.receipts[role].update(logical_B=total,sha256=h.hexdigest())
            self.q[role].put(None)

    def take(self,role):
        while not self.cancelled.is_set():
            try: value=self.q[role].get(timeout=.5)
            except queue.Empty: continue
            if isinstance(value,Path):
                data=value.read_bytes()
                value.unlink()
                with self.backlog_lock: self.temporary.discard(value)
                return data
            return value
        return None

    def pack(self):
        coder=LZ4()
        chunk=None
        try:
            def emit(s,c):
                nonlocal chunk
                if chunk is None or chunk.tell()>=CHUNK:
                    if chunk: chunk.close()
                    chunk=self.allocate(0)
                s_pack=coder.compress(s) if s else b""
                use_delta=bool(s and len(s)==len(c))
                c_pack=coder.compress(xor_bytes(c,s)) if use_delta else (coder.compress(c) if c else b"")
                if use_delta and len(c_pack)>=len(c):
                    c_pack=coder.compress(c)
                    use_delta=False
                chunk.write(HEADER.pack(len(s),len(c),len(s_pack),len(c_pack),int(use_delta)))
                chunk.write(s_pack)
                chunk.write(c_pack)
                self.physical_bytes+=HEADER.size+len(s_pack)+len(c_pack)
            prefix=self.offset
            while prefix and not self.cancelled.is_set():
                s=self.take(0)
                if s is None: raise OSError("server stream ended in its prefix")
                emit(s,b"")
                prefix-=len(s)
            done=[False,False]
            while not all(done) and not self.cancelled.is_set():
                a=None if done[0] else self.take(0)
                b=None if done[1] else self.take(1)
                done=[a is None,b is None]
                if a is not None or b is not None: emit(a or b"",b or b"")
        finally:
            if chunk: chunk.close()
        self.volume_bytes={str(d.parent if d.parent!=self.work else Path("project")):
            sum(p.stat().st_size for p in self.chunks[0] if p.parent==d) for d in self.locations}
        for r in self.receipts:
            r.update(archive_stored_B=self.physical_bytes,archive_by_volume_B=self.volume_bytes)

    def replay(self,role):
        h=hashlib.sha256()
        count=0
        coder=LZ4()
        with self.pipes[role].open("wb") as out:
            for path in self.chunks[0]:
                with path.open("rb") as src:
                    while not self.cancelled.is_set():
                        header=src.read(HEADER.size)
                        if not header: break
                        ns,nc,ls,lc,delta=HEADER.unpack(header)
                        if not (ls<=ns<=BLOCK and lc<=nc<=BLOCK and delta in (0,1)):
                            raise OSError("invalid paired storage frame")
                        if role==0 or delta:
                            data=src.read(ls)
                            if len(data)!=ls: raise OSError("truncated server frame")
                            s=coder.decompress(data,ns) if ns else b""
                        else: src.seek(ls,1)
                        if role==1:
                            data=src.read(lc)
                            if len(data)!=lc: raise OSError("truncated client frame")
                            c=coder.decompress(data,nc) if nc else b""
                            raw=xor_bytes(c,s) if delta else c
                        else:
                            src.seek(lc,1)
                            raw=s
                        out.write(raw)
                        h.update(raw)
                        count+=len(raw)
        receipt=self.receipts[role]
        receipt.update(replayed_B=count,verified=(count==receipt["logical_B"] and h.hexdigest()==receipt["sha256"]))
        if not receipt["verified"]: raise OSError("paired archive readback mismatch")

    def start(self,stage):
        if stage=="online": return super().start(stage)
        self.stage=stage
        def safe(target,*args):
            try: target(*args)
            except Exception as e:
                if not self.cancelled.is_set(): self.errors.append(str(e))
                self.cancelled.set()
        self.threads=[threading.Thread(target=safe,args=(self.capture,i),daemon=True) for i in range(2)]
        self.threads.append(threading.Thread(target=safe,args=(self.pack,),daemon=True))
        for thread in self.threads: thread.start()

    def cleanup_pending(self):
        with self.backlog_lock:
            for path in list(self.temporary):
                path.unlink(missing_ok=True)
                self.temporary.discard(path)
