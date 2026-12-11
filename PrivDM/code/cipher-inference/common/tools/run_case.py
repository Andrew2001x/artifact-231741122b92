"""Run one real DEALER/SERVER/CLIENT experiment in a unique private directory."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0, str(ROOT))
from fixed import operator_fixture, Q
from matched_schedule import MATCHED_STEPS

RESULTS = Path(os.environ.get("FDM_CIPHER_RESULTS", ROOT / "results/cipher")).resolve()
BIN = Path(os.environ.get("FDM_CIPHER_BINARY", ROOT / "build/cipher-measured/benchmark-fdm"))
TEMPLATE = ROOT / "upstream/FSSDM/code/cipher-inference/DDPM2/benchmarks/ddpm_bench_config.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def parse_measure(path, scope):
    lines = path.read_text(errors="replace").splitlines()
    pattern = rf"FDM_MEASURE {scope} wall_ms=([\d.]+) key_ms=(\d+) tx=(\d+) rx=(\d+)"
    values = [parse.groups() for line in lines if (parse := re.fullmatch(pattern, line))]
    if len(values) != 1:
        raise ValueError(f"Missing or ambiguous timed interval in {path}")
    elapsed, key, sent, received = values[0]
    out = {"wall_ms":float(elapsed), "key_read_ms":int(key), "tx":int(sent), "rx":int(received)}
    totals = [line.split(",")[1] for line in lines if line.startswith("[PROFILE_TIMER_TABLE] end-to-end,")]
    out["protocol_ms"] = float(totals[0]) if totals else max(0., float(elapsed)-int(key))
    if scope == "request" and len(totals) != 1:
        raise ValueError("Missing total_eval profile")
    return out


def process_env(role):
    settings = {"SHARK_MINIMAL_TERMINAL":"0", "SHARK_COMM_PROGRESS":"0","SHARK_KEYGEN_PROGRESS":"1",
                "SHARK_KEYBUF_IO_MB":"32","OMP_DYNAMIC":"FALSE","OMP_WAIT_POLICY":"PASSIVE",
                "GOMP_SPINCOUNT":"0","OMP_PROC_BIND":"close","OMP_PLACES":"cores"}
    cpus = {2:"0-23",0:"0-15",1:"24-39"}[role]
    prefix = ("DEALER", "SERVER", "CLIENT")[(2, 0, 1).index(role)]
    cpus = os.environ.get("FDM_"+prefix+"_CORES", cpus)
    lo,hi = map(int,cpus.split("-"))
    settings["OMP_NUM_THREADS"] = str(hi-lo+1)
    return cpus, settings


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_roles(folder, argv, port, rec, key_paths, store=None):
    def spawn(role, stream):
        cpus, settings = process_env(role)
        addr = [] if role==2 else ["127.0.0.1", str(port)]
        cmd = ["taskset", "-c", cpus, str(folder/"benchmark-fdm"), str(role), *addr, *argv]
        return subprocess.Popen(cmd, cwd=folder, env={**os.environ, **settings}, stdout=stream, stderr=subprocess.STDOUT)
    for check in (port, port+3):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1",check))
    rec.update(status="offline", port=port, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    write_json(folder/"record.json", rec)
    with (folder/"dealer.log").open("w") as stream:
        if store: store.start("offline")
        start = time.monotonic()
        proc = spawn(2,stream)
        finished = threading.Event()
        space_errors = []
        def watch_space():
            while not finished.wait(1):
                if store:
                    if store.errors:
                        space_errors.extend(store.errors)
                        stop(proc)
                        return
                    continue
                for location in set(k.parent for k in key_paths):
                    if shutil.disk_usage(location).free < (8 << 30):
                        space_errors.append("insufficient space for offline material on "+str(location))
                        stop(proc)
                        return
        watch = threading.Thread(target=watch_space,daemon=True)
        watch.start()
        try:
            rec["dealer_exit"] = proc.wait()
            rec["offline_s"] = time.monotonic()-start
            if space_errors: raise OSError(space_errors[0])
            if proc.returncode: raise RuntimeError(f"DEALER exit {proc.returncode}")
            if store:
                store.finish()
                rec["offline_s"] = time.monotonic()-start
        finally:
            finished.set()
            watch.join()
            stop(proc)
            rec.setdefault("offline_s",time.monotonic()-start)
            rec["key_server_B"],rec["key_client_B"] = ([r.get("logical_B",0) for r in store.receipts] if store
                else [p.stat().st_size if p.is_file() else 0 for p in key_paths])
    rec.update(status="waiting_online")
    write_json(folder/"record.json",rec)
    online_lock = os.getenv("FDM_ONLINE_LOCK_PORT")
    reservation = lock(RESULTS/"control"/f"port-{online_lock}.lock") if online_lock and int(online_lock)!=port else contextlib.nullcontext()
    with reservation, (folder/"server.log").open("w") as sv, (folder/"client.log").open("w") as cl:
        rec.update(status="online",online_started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        write_json(folder/"record.json",rec)
        if store: store.start("online")
        server = spawn(0,sv)
        try:
            client = spawn(1,cl)
            try:
                while True:
                    codes = (server.poll(),client.poll())
                    if store and store.errors: raise OSError(store.errors[0])
                    if any(v not in (None,0) for v in codes) or all(v is not None for v in codes): break
                    time.sleep(.1)
                if codes != (0,0): raise RuntimeError(f"online exits {codes}")
                if store: store.finish()
            finally:
                stop(client)
                rec["client_exit"] = client.returncode
        finally:
            stop(server)
            rec["server_exit"] = server.returncode


def run(case, tag="", port=42069, *, binary_path=None):
    os.umask(0o077)
    kind, variant, h, w, c, cols, steps, rep = case
    label = f"{kind}-{variant}-{h}x{w}x{c}-c{cols}-s{steps}-r{rep}" + (("-"+tag) if tag else "")
    if not re.fullmatch("[a-zA-Z0-9_.-]+",label):
        raise ValueError("Invalid case name")
    parent = RESULTS/"runs"/label
    parent.mkdir(parents=True,exist_ok=True)
    with lock(parent/"case.lock"):
        if (parent/"complete.json").is_file():
            return json.loads((parent/"complete.json").read_text())
        work = Path(tempfile.mkdtemp(prefix="attempt-",dir=parent))
        native_bin = BIN.with_name("benchmark-native-frozen")
        binary = binary_path or (native_bin if kind == "native" and native_bin.is_file() else BIN)
        try:
            os.link(binary, work/"benchmark-fdm")
        except OSError:
            shutil.copy2(binary, work/"benchmark-fdm")
        cfg = json.loads(TEMPLATE.read_text())
        cfg["runtime"]["steps"] = steps
        write_json(work/"config.json",cfg)
        seed = 20260304 + rep
        args = ["--config","config.json","--seed",str(seed)]
        rec = dict(kind=kind,variant=variant,h=h,w=w,c=c,cols=cols,steps=steps,rep=rep,seed=seed,tag=tag,
                   path=str(work.relative_to(RESULTS)),binary_sha256=digest(work/"benchmark-fdm"),
                   affinity={str(role):process_env(role) for role in (2,0,1)}, fixed_fraction_bits=24,
                   sha_config=digest(work/"config.json"), status="preparing")
        if kind == "native":
            scope = "request"
        elif kind == "matched":
            from matched_reference import prepare_matched_case
            meta = prepare_matched_case(work, variant, steps, seed)
            rec.update(checkpoint_sha256=meta["checkpoint_sha256"],input_sha256=meta["input_sha256"],
                       timesteps=meta["timesteps"],previous=meta["previous"],schedule_steps=meta["schedule_steps"],
                       frozen_policy_indices=meta["frozen_policy_indices"],class_label=meta["class_label"],
                       residual_blocks=meta["residual_blocks"],attention=meta["attention"])
            args += ["--matched",variant]
            scope = "request"
        else:
            scope = "operator"
            operator_fixture(work,kind,variant,h,w,c,cols,seed,reference=bool(tag) or kind=="calibrate")
            args += ["--op",kind,"--variant",variant,"--h",str(h),"--w",str(w),"--c",str(c),"--cols",str(cols)]
            if os.environ.get('FDM_CONFIG'):
                from secure_diff_nas.cli import config
                settings=config(Path(os.environ['FDM_CONFIG']))
                if settings.get('dataset')=='cifar10':
                    args += ['--groups',str(settings['model']['num_groups']),
                             '--epsilon',str(settings['group_epsilon']),'--correct-norm-scale','1']
            rec["input_sha256"] = digest(work/"input.i64")
        key_paths = [work/"server.dat",work/"client.dat"]
        # Optional, user-owned local scratch for a file that exceeds the project volume.
        storage_mode = os.getenv("FDM_KEY_STORE","paired" if kind=="matched" and steps==MATCHED_STEPS else "files")
        split = storage_mode in ("paired","segmented")
        store = None
        if storage_mode=="paired":
            from paired_storage import PairedStorage
            offset=0
            if kind=="matched":
                shapes=(line.split()[3:] for line in (work/"weights/index.txt").read_text().splitlines())
                words=sum(math.prod(map(int,shape)) for shape in shapes)
                offset=max(0,(words-784-10)*8)
            store=PairedStorage(work,offset)
        elif split:
            from key_storage import KeyStorage
            store = KeyStorage(work)
        rec["key_storage"] = {"paired":"offline paired lossless segments, local FIFO readback",
                              "segmented":"offline LZ4 segments, local FIFO readback",
                              "files":"ordinary local files"}[storage_mode]
        micro_scratch=os.getenv("FDM_OPERATOR_KEY_DIR") if kind not in ("native","matched") and not split else None
        scratch = micro_scratch or (os.getenv("FDM_CLIENT_KEY_DIR") if not split else None)
        if scratch:
            loc = Path(scratch).resolve()
            loc.mkdir(parents=True,exist_ok=True)
            scratch_dir = Path(tempfile.mkdtemp(prefix="fdm-keys-",dir=loc))
            key_paths[1] = scratch_dir/"client.dat"
            (work/"client.dat").symlink_to(key_paths[1])
            if micro_scratch:
                key_paths[0]=scratch_dir/"server.dat"
                (work/"server.dat").symlink_to(key_paths[0])
                rec["key_storage"]="ordinary files on operator scratch: "+str(loc)
        try:
            with lock(RESULTS/"control"/f"port-{port}.lock"):
                if store: store.setup()
                run_roles(work,args,port,rec,key_paths,store)
            s = parse_measure(work/"server.log",scope)
            k = parse_measure(work/"client.log",scope)
            if s["rx"]!=k["tx"] or k["rx"]!=s["tx"]:
                raise ValueError(f"Endpoint byte deltas disagree: {s} {k}")
            rec.update(server=s,client=k,comm_B=s["tx"]+k["tx"],latency_ms=k["wall_ms"],
                       protocol_ms=max(s["protocol_ms"],k["protocol_ms"]))
            if kind == "native":
                from PIL import Image
                image = Image.open(work/"ddpm_out.jpg")
                image.load()
                if image.size != (28,28): raise ValueError(f"invalid native output size {image.size}")
                rec["image_sha256"] = digest(work/"ddpm_out.jpg")
                progress = [l for l in (work/"client.log").read_text().splitlines() if re.fullmatch(r"step\d+",l)]
                if progress != [f"step{i}" for i in range(1,steps+1)]:
                    raise ValueError(f"incomplete native denoising steps: {progress}")
            elif kind == "matched":
                from matched_reference import verify_matched_case
                rec.update(verify_matched_case(work, variant, steps, compare=(tag=="validation-five")))
                if "max_abs_lsb" in rec: rec["q24_equal"] = (rec["max_abs_lsb"]==0)
            elif (work/"expected.i64").is_file():
                expected = np.fromfile(work/"expected.i64", dtype="<i8")
                actual = np.fromfile(work/"output.i64", dtype="<i8")
                if expected.shape!=actual.shape or not actual.size: raise ValueError("output shape mismatch")
                delta = max(abs(int(a)-int(b)) for a,b in zip(actual,expected))
                rec.update(max_abs_lsb=delta, max_abs_error=delta/Q, tolerance_lsb=0)
                if kind=="softmax":
                    rec["max_row_sum_error"]=max(abs(sum(map(int,row))-Q) for row in actual.reshape(h,w))/Q
                rec["q24_equal"] = (delta==0)
                if kind=="calibrate" and delta:
                    raise ValueError(f"calibration differs from reference by {delta} LSB")
            elif (work/"output.i64").stat().st_size!=h*w*c*8:
                raise ValueError("operator returned an incomplete tensor")
            rec["cost_measured"] = True
            rec["status"] = "complete"
            if store: rec["key_streams"]=store.receipts
            write_json(parent/"complete.json",rec)
        except Exception as exc:
            rec.update(status="failed",error=str(exc))
        finally:
            if store:
                rec["key_streams"]=store.receipts
                store.close()
            write_json(work/"record.json",rec)
            # Only this attempt's freshly generated, single-use keys are disposable.
            for key in key_paths:
                if key.exists(): key.unlink()
            if scratch:
                (work/"client.dat").unlink(missing_ok=True)
                if micro_scratch: (work/"server.dat").unlink(missing_ok=True)
                scratch_dir.rmdir()
        print(label, rec["status"],rec.get("error",rec.get("latency_ms")),flush=True)
        return rec


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("kind"); ap.add_argument("variant")
    for name,default in (("h",1),("w",1),("c",1),("cols",1),("steps",1),("rep",0),("port",42069)):
        ap.add_argument("--"+name,type=int,default=default)
    ap.add_argument("--tag",default="")
    a=ap.parse_args()
    rec=run((a.kind,a.variant,a.h,a.w,a.c,a.cols,a.steps,a.rep),a.tag,a.port)
    sys.exit(rec["status"]!="complete")


if __name__=="__main__":
    main()
