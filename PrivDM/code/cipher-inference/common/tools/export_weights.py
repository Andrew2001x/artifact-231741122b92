"""Convert the two frozen private checkpoints for SHARK, using the project's Flax environment."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream/CipherDM-April"))
from secure_diff_nas.model import noise, schedule
from fixed import enc
from matched_schedule import MATCHED_STEPS, PREVIOUS, SAMPLER_FILE, TIMESTEPS


def positions(ts, width):
    half = width // 2
    freq = jnp.exp(jnp.arange(half) * (-np.log(10000.)/half))
    emb = jnp.asarray(ts)[:,None]*freq[None,:]
    return enc(np.asarray(jnp.concatenate((jnp.sin(emb),jnp.cos(emb)),axis=1)))


def write_tensors(target, values, digest):
    desc = []
    for i,(key,value) in enumerate(sorted(values.items())):
        arr = enc(value)
        if arr.ndim == 4:
            arr = arr.transpose(3,0,1,2)
        filename=f"tensor-{i:03d}.i64"
        arr.astype("<i8").tofile(target/filename)
        desc.append(" ".join(map(str,(key,filename,value.ndim,*value.shape))))
    (target/"index.txt").write_text("\n".join(desc)+"\n")
    (target/"checkpoint.sha256").write_text(digest+"\n")


def export_sampler(private):
    from flax_ddpm.diffusion import generate_cosine_schedule
    ts, prevs = schedule(MATCHED_STEPS)
    if tuple(ts) != TIMESTEPS or tuple(prevs) != PREVIOUS:
        raise ValueError("The project DDIM grid differs from the formal SHARK experiment")
    alpha = np.cumprod(1 - np.asarray(generate_cosine_schedule(1000),dtype=np.float64)).astype(np.float32)
    def scalar(value): return float(np.float32(value))
    transitions = [[int(t), int(p), scalar(jnp.sqrt(1-alpha[t])), scalar(1/jnp.sqrt(alpha[t])),
                    scalar(jnp.sqrt(alpha[p])), scalar(jnp.sqrt(1-alpha[p]))] for t,p in zip(ts,prevs)]
    # Match the released public sinusoidal embedding, including float32 rounding.
    position = positions(ts,32)
    with tempfile.NamedTemporaryFile(dir=private, suffix=".npz", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        np.savez(temp_path, transitions=np.asarray(transitions), position=position)
        temp_path.replace(private / SAMPLER_FILE)
    finally:
        temp_path.unlink(missing_ok=True)
    print(SAMPLER_FILE, list(zip(ts.tolist(), prevs.tolist())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampler-only", action="store_true", help="Reuse the exported checkpoints and noise")
    args = parser.parse_args()
    os.umask(0o077)
    private = ROOT / "build/cipher-fixtures"
    private.mkdir(parents=True, exist_ok=True)
    export_sampler(private)
    if args.sampler_only:
        return
    manifests = json.loads((ROOT / "results/frozen_manifest.json").read_text())["models"]
    for label, name in (("teacher","G01"), ("student","A32d2_decoder")):
        frozen = next(v for v in manifests.values() if v["name"] == name)
        path = ROOT / frozen["checkpoint"]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != frozen["checkpoint_sha256"]:
            raise ValueError(f"checkpoint {path} no longer matches the frozen weights")
        target = private / label
        target.mkdir(exist_ok=True)
        if label == "teacher":
            with path.open("rb") as file:
                state = pickle.load(file)["ema_params"]["model"]
            values = {"/".join(k):np.asarray(v) for k,v in flatten_dict(state).items()}
        else:
            with np.load(path) as archive:
                values = {k:archive[k] for k in archive.files}
        write_tensors(target,values,sha)
        print(label,len(values),sha,flush=True)
    for rep in range(3):
        seed = 20260304 + rep
        enc(np.asarray(noise(seed,[0]))).astype("<i8").tofile(private / f"noise-{seed}.i64")


if __name__ == "__main__":
    main()
