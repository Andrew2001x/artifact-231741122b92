"""Matched five-step plaintext validation and synchronized generator timings."""
import hashlib
import os
import tempfile
from pathlib import Path

import jax
import numpy as np

from .backend_refinement import PARENT, VARIANT, encoder_decoder_gate
from .cli import config
from .final import load_sampler
from .io import read, save, sha
from .model import schedule
from .search import encode_policy


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    cfg = config(Path(os.getenv("FDM_CONFIG", "secure_diff_nas/configs/mnist_search.yaml")))
    root = Path(cfg["run_dir"])
    out = root / "cipher_refinement"
    out.mkdir(exist_ok=True)
    manifest = root / "frozen_manifest.json"
    model = next(r for r in read(manifest)["models"].values() if r["name"] == PARENT)
    sampler = load_sampler(dict(cfg), model)
    steps = 5
    times, previous = schedule(steps)
    frozen = model["schedule"]
    original = [frozen[i * len(frozen) // steps] for i in range(steps)]
    routes = {"FSSDM": None, PARENT: original, VARIANT: encoder_decoder_gate(original)}
    names = list(routes)
    ids = sampler.ids["validation"]
    labels = sampler.labels[ids]
    seed = cfg["seed"] + 301
    replica = {name: [] for name in names}
    history = []
    metadata = {}
    if len(ids) != cfg["validation"] or len(set(ids)) != len(ids):
        raise ValueError("invalid validation indices")
    with np.load(root / "step_sweep/steps5.npz") as archived:
        for field, expected in (("reference_indices",ids), ("labels",labels), ("seed",seed),
                                ("timesteps",times), ("previous_timesteps",previous),
                                ("codes",np.stack([encode_policy(p) for p in original]))):
            np.testing.assert_array_equal(archived[field], expected)
        historical = archived["images"]

    with tempfile.TemporaryDirectory(dir=out) as work:
        scratch = Path(work) / "timing.npz"
        for batch, repeats in ((1,12), (cfg["batch"],3)):
            sampler.cfg["batch"] = batch
            for name in names:
                sampler.generate(routes[name],ids[:batch],labels[:batch],seed,steps,scratch)
            for rep in range(repeats):
                # Rotate first position across policies in both timing experiments.
                offset = rep % len(names)
                for name in names[offset:] + names[:offset]:
                    take = slice(rep,rep+1) if batch == 1 else slice(None)
                    path = out / f"{name}.npz" if batch > 1 and rep == 0 else scratch
                    elapsed = sampler.generate(routes[name],ids[take],labels[take],seed,steps,path)
                    history.append(dict(model=name,batch=batch,rep=rep,n=len(ids[take]),elapsed_s=elapsed))
                    if batch > 1:
                        with np.load(path) as pack:
                            images = pack["images"]
                            np.testing.assert_array_equal(pack["reference_indices"], ids)
                            np.testing.assert_array_equal(pack["labels"], labels)
                            if images.shape != historical.shape or images.dtype != np.float32 or not np.isfinite(images).all():
                                raise ValueError(f"unexpected plaintext image tensor for {name}")
                            replica[name].append(digest(images))
                            if rep == 0:
                                metadata[name] = dict(images_sha256=replica[name][0],
                                                      range=[float(images.min()),float(images.max())],
                                                      codes_sha256=digest(pack["codes"]))
                                if name == PARENT:
                                    metadata[name]["max_difference_from_archived_images"] = float(np.max(abs(images-historical)))
                    print(name, "batch", batch, "round", rep+1, "seconds", round(elapsed,4), flush=True)
    for name in names:
        metadata[name]["distinct_full_run_image_digests"] = len(set(replica[name]))
    save(out/"plain_timing.json", dict(
        n=len(ids),seed=seed,validation_indices_sha256=digest(ids),labels_sha256=digest(labels),
        timesteps=times.tolist(),previous=previous.tolist(),gpu=jax.devices()[0].device_kind,
        jax_version=jax.__version__,manifest_sha256=sha(manifest),parent_checkpoint_sha256=model["checkpoint_sha256"],
        teacher_checkpoint_sha256=cfg["release_sha256"],models=metadata,runs=history))


if __name__ == "__main__":
    main()
