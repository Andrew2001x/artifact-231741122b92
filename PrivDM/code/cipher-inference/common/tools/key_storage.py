"""Sequential, lossless local storage for preprocessing files larger than one volume.

SHARK writes and reads its usual server.dat and client.dat streams. All offline
writers finish before the online peers start. Original byte counts and readback
hashes apply to the uncompressed streams, including the SHARK headers.
"""
import ctypes
import ctypes.util
import hashlib
import os
from pathlib import Path
import shutil
import struct
import tempfile
import threading

BLOCK=2 << 20
CHUNK=512 << 20
FRAME=struct.Struct("<II")


class LZ4:
    def __init__(self):
        self.lib=ctypes.CDLL(ctypes.util.find_library("lz4") or "liblz4.so.1")
        self.lib.LZ4_compressBound.argtypes=[ctypes.c_int]
        self.lib.LZ4_compress_default.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        self.lib.LZ4_decompress_safe.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
        self.buf=ctypes.create_string_buffer(self.lib.LZ4_compressBound(BLOCK))

    def compress(self,raw):
        size=self.lib.LZ4_compress_default(raw,self.buf,len(raw),len(self.buf))
        if size<=0: raise OSError("LZ4 encoder failed")
        return self.buf[:size] if size<len(raw) else raw

    def decompress(self,data,n):
        if len(data)==n: return data
        count=self.lib.LZ4_decompress_safe(data,self.buf,len(data),n)
        if count!=n: raise OSError("damaged preprocessing frame")
        return self.buf[:count]


class KeyStorage:
    def __init__(self,work):
        self.work=work
        self.pipes=[work/(r+".dat") for r in ("server","client")]
        self.locations=[]
        self.chunks=[[],[]]
        self.receipts=[{},{}]
        self.errors=[]
        self.threads=[]
        self.cancelled=threading.Event()
        self.guard=threading.Lock()
        self.stage=None

    def setup(self):
        # Each location is a new 0700 directory. Only files recorded here can be removed.
        for base in (self.work,Path("/tmp"),Path("/dev/shm")):
            d=Path(tempfile.mkdtemp(prefix="fdm-preproc-",dir=base))
            self.locations.append(d)
        for path in self.pipes: os.mkfifo(path,0o600)

    def allocate(self,role):
        with self.guard:
            by_space=[(shutil.disk_usage(d).free-
                       ((24 if d.parent==self.work else 16)<<30),d) for d in reversed(self.locations)]
            available,d=next(((n,p) for n,p in by_space if n>=CHUNK*2),max(by_space))
            if available<CHUNK*2: raise OSError("local volumes lack room for more completed offline material")
            file=d/f"role-{role}-part-{len(self.chunks[role]):05d}.lz4blk"
            self.chunks[role].append(file)
            return file.open("xb")

    def store(self,role):
        coder=LZ4()
        h=hashlib.sha256()
        raw_bytes=stored=0
        chunk=None
        try:
            with self.pipes[role].open("rb") as source:
                while not self.cancelled.is_set():
                    raw=source.read(BLOCK)
                    if not raw: break
                    if chunk is None or chunk.tell()>=CHUNK:
                        if chunk is not None: chunk.close()
                        chunk=self.allocate(role)
                    packed=coder.compress(raw)
                    chunk.write(FRAME.pack(len(raw),len(packed)))
                    chunk.write(packed)
                    h.update(raw)
                    raw_bytes+=len(raw)
                    stored+=len(packed)+FRAME.size
        finally:
            if chunk is not None: chunk.close()
        self.receipts[role].update(logical_B=raw_bytes,stored_B=stored,sha256=h.hexdigest(),
            by_volume_B={str(d.parent if d.parent!=self.work else Path("project")):
                         sum(p.stat().st_size for p in self.chunks[role] if p.parent==d) for d in self.locations})

    def replay(self,role):
        coder=LZ4()
        sent=0
        h=hashlib.sha256()
        with self.pipes[role].open("wb") as output:
            for part in self.chunks[role]:
                with part.open("rb") as source:
                    while not self.cancelled.is_set():
                        header=source.read(FRAME.size)
                        if not header: break
                        n,size=FRAME.unpack(header)
                        if not 0<size<=n<=BLOCK: raise OSError("invalid preprocessing frame length")
                        data=source.read(size)
                        if len(data)!=size: raise OSError("truncated preprocessing segment")
                        raw=coder.decompress(data,n)
                        output.write(raw)
                        h.update(raw)
                        sent+=n
                if self.cancelled.is_set(): return
        receipt=self.receipts[role]
        receipt.update(replayed_B=sent,verified=(sent==receipt["logical_B"] and h.hexdigest()==receipt["sha256"]))
        if not receipt["verified"]: raise OSError("preprocessing readback differs from dealer output")

    def start(self,stage):
        self.stage=stage
        worker=self.store if stage=="offline" else self.replay
        def safe(role):
            try: worker(role)
            except Exception as error:
                if not self.cancelled.is_set(): self.errors.append(f"{stage} key stream {role}: {error}")
        self.threads=[threading.Thread(target=safe,args=(i,),daemon=True) for i in range(2)]
        for thread in self.threads: thread.start()

    def finish(self):
        for thread in self.threads: thread.join()
        self.threads=[]
        if self.errors: raise OSError(self.errors[0])
        if self.stage=="offline" and any(not r.get("logical_B") for r in self.receipts):
            raise OSError("empty preprocessing stream")

    def close(self):
        self.cancelled.set()
        for path in self.pipes:
            if path.is_fifo():
                # Release a reader/writer still waiting in open after an early role exit.
                fd=os.open(path,os.O_RDWR|os.O_NONBLOCK)
                os.close(fd)
        for thread in self.threads: thread.join(timeout=5)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("preprocessing stream helper has not exited")
        self.cleanup_pending()
        for paths in self.chunks:
            for path in paths: path.unlink(missing_ok=True)
        for path in self.pipes:
            if path.is_fifo(): path.unlink()
        for folder in self.locations: folder.rmdir()

    def cleanup_pending(self):
        pass
