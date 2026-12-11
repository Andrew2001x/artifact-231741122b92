"""Prepare versioned public dependencies for a clean Linux research workspace."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import requests


ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/"assets"
UPSTREAM=ROOT/"upstream"
ARCHIVED_SOURCES={
    "CipherDM-April":{"flax_ddpm/unet.py":"97742f9f1a6fd98682226c3a45667b0441d77ac3a195a878e9372a412e893bd0",
                      "flax_ddpm/diffusion.py":"7dbde0a810f37f430cb8578e8c93675229ed3254e87c4a8e76f0d704d1a8c3dc"},
    "FSSDM":{"code/plain-inference/DDPM/plain.py":"b1e1bb5d65329f3a164f8aaf1cb5efbe8d6d3d7ffed6354622927d0bb326614e",
             "code/plain-inference/DDPM/plain_kid_jax.py":"841b0aab0b337a1a516d5693a554483474848b15fba03034bea6876aad4a1bb0",
             "code/plain-inference/DDPM/ssim_common.py":"e25d98f1e723527ced4b1a6e0ce45b4a4b0ee6e33e1dd5082617147b111d77a9"}}


def checked_file(path,digest,url):
    def verify(p):
        h=hashlib.sha256()
        with p.open("rb") as src:
            for chunk in iter(lambda:src.read(1<<20),b""): h.update(chunk)
        return h.hexdigest()==digest
    if path.exists() and verify(path): return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".download")
    with requests.get(url,stream=True,timeout=(12,90)) as r, tmp.open("wb") as out:
        r.raise_for_status()
        for block in r.iter_content(chunk_size=1<<20): out.write(block)
    if not verify(tmp): raise ValueError("Unexpected digest for "+path.name)
    os.replace(tmp,path)


def checkout(folder,url,digest):
    if folder.exists():
        if not (folder/".git").is_dir() and all((folder/name).is_file() and hashlib.sha256((folder/name).read_bytes()).hexdigest()==expected
                                                for name,expected in ARCHIVED_SOURCES[folder.name].items()): return
        found=subprocess.run(["git","-C",str(folder),"rev-parse","HEAD"],capture_output=True,text=True)
        if found.returncode!=0 or found.stdout.strip()!=digest:
            raise ValueError("Use a fresh destination or supply the pinned Git tree at "+str(folder))
        return
    subprocess.run(["git","clone","--no-checkout",url,str(folder)],check=True)
    subprocess.run(["git","-C",str(folder),"checkout","--detach",digest],check=True)


def main():
    ASSETS.mkdir(exist_ok=True)
    UPSTREAM.mkdir(exist_ok=True)
    checkout(UPSTREAM/"FSSDM","https://github.com/Andrew2001x/FSSDM.git","3d4aac98de59fd4c708f12eeba803b5aa15d8c4a")
    checkout(UPSTREAM/"CipherDM-April","https://github.com/Zhaoxinxinzi/CipherDM.git","17e15ed4f12c75b057672e207156118e0e3027b4")
    files={"train-images-idx3-ubyte.gz":"440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
           "train-labels-idx1-ubyte.gz":"3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"}
    for name,digest in files.items():
        checked_file(ASSETS/name,digest,"https://storage.googleapis.com/cvdf-datasets/mnist/"+name)
    checked_file(ASSETS/"inception.py","c6183fff54dd240fe66d53d207f4bd28c06fde98c21b5525f10ca0cc5cef7780",
                 "https://raw.githubusercontent.com/mseitzer/pytorch-fid/b9c18118d082cbd263c1b8963fc4221dc1cbb659/src/pytorch_fid/inception.py")
    checked_file(ASSETS/"pt_inception-2015-12-05-6726825d.pth","6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
                 "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth")
    torch_cache=Path(os.environ.get("TORCH_HOME",Path.home()/".cache/torch"))/"hub/checkpoints"
    checked_file(torch_cache/"inception_v3_google-0cc3c7bd.pth","0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",
                 "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth")
    teacher=ASSETS/"teacher.msgpack"
    if not teacher.exists():
        release=UPSTREAM/"release"
        pattern=r"^Supplementary Material/model/DDPM/.*2026-04-20-15-53-iteration-40000-best[.]msgpack$"
        subprocess.run([sys.executable,str(ROOT/"tools/release_zip.py"),"--match",pattern,"--extract",str(release),"--limit","1"],check=True)
        (source,)=list((release/"Supplementary Material/model/DDPM").glob("*2026-04-20-15-53-iteration-40000-best.msgpack"))
        shutil.copyfile(source,teacher)
    if hashlib.sha256(teacher.read_bytes()).hexdigest()!="2f7554453471f7f893cba78e067cf008950adaf601f68b0f7d9b341e5972ff18":
        raise ValueError("Released EMA checkpoint checksum mismatch")


if __name__=="__main__": main()
