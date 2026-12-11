"""Real SSH scratch round-trip for both paired preprocessing streams."""
from pathlib import Path
import tempfile
import threading
import uuid

from bridge_storage import BridgePairedStorage,ColdChunk


def main():
    cfg=Path('results/cifar10_joint_fss_v1/secure/key-bridge.json')
    class ForcedBridge(BridgePairedStorage):
        def allocate(self,role):
            chunk=ColdChunk(self.bridge,f'{self.session}-{len(self.cold)}.lz4blk')
            self.cold.append(chunk);self.chunks[role].append(chunk)
            return chunk.open('wb')
    with tempfile.TemporaryDirectory(prefix='bridge-smoke-',dir=cfg.parent) as name:
        work=Path(name);prefix=b'owner-private-prefix'*4096
        body=bytes(range(256))*32768
        expected=[prefix+body,body[::-1]]
        store=ForcedBridge(work,len(prefix),cfg);store.setup()
        try:
            store.start('offline')
            def write(role):
                with store.pipes[role].open('wb') as out:out.write(expected[role])
            threads=[threading.Thread(target=write,args=(role,)) for role in range(2)]
            for thread in threads:thread.start()
            for thread in threads:thread.join()
            store.finish()
            store.start('online');actual=[None,None]
            def read(role):
                with store.pipes[role].open('rb') as source:actual[role]=source.read()
            threads=[threading.Thread(target=read,args=(role,)) for role in range(2)]
            for thread in threads:thread.start()
            for thread in threads:thread.join()
            store.finish()
            assert actual==expected
            assert all(row['verified'] for row in store.receipts)
            print('paired SSH replay exact for both streams; bytes:',[len(v) for v in actual],flush=True)
        finally:store.close()


if __name__=='__main__':main()
