"""Fail-fast CIFAR-10 adaptation checks; no metric in this module is a paper result."""

import argparse
from pathlib import Path

from .cli import config
from .datasets import dataset_spec, load_dataset, stratified_splits, validate_cifar_config
from .diffusion_schedule import load as load_diffusion_schedule
from .io import save


def contract(cfg, output):
    schedule = load_diffusion_schedule(cfg)
    report = {
        "kind": "cifar10_contract_smoke",
        "status": "pass",
        **validate_cifar_config(cfg),
        "diffusion_schedule_sha256": schedule["schedule_sha256"],
    }
    save(output, report)
    return report


def data(cfg, output):
    if dataset_spec(cfg).name!="cifar10": raise ValueError("CIFAR data check requires dataset: cifar10")
    train_images, train_labels = load_dataset(cfg, "train")
    partition = stratified_splits(train_labels, cfg)
    run = Path(cfg["run_dir"])
    run.mkdir(parents=True, exist_ok=True)
    split_file = Path(cfg.get("split_indices",run/"split_indices.npz"))
    split_file.parent.mkdir(parents=True,exist_ok=True)
    import numpy as np
    np.savez_compressed(split_file, **partition)
    spec = dataset_spec(cfg)
    counts = {name: int(len(ids)) for name, ids in partition.items()}
    report = {
        "kind": "cifar10_dataset_check",
        "status": "pass",
        "dataset": spec.to_dict(),
        "train_shape": list(train_images.shape),
        "train_class_counts": np.bincount(train_labels, minlength=spec.num_classes).tolist(),
        "official_test_accessed": False,
        "partitions": counts,
        "split_indices": str(split_file),
    }
    save(output, report)
    save(run / "dataset-manifest.json", report)
    return report


def model(cfg, output, batch=10):
    validate_cifar_config(cfg)
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as error:
        raise RuntimeError("model check requires the JAX/Flax experiment environment") from error
    import numpy as np
    from .model import Backbone, noise
    bb = Backbone(cfg)
    ids = np.arange(batch, dtype=np.uint32)
    labels = np.arange(batch, dtype=np.int32) % bb.spec.num_classes
    x = noise(int(cfg["seed"]), ids, bb.image_shape)
    regrouped = jnp.concatenate((noise(int(cfg["seed"]),ids[:3],bb.image_shape),
                                 noise(int(cfg["seed"]),ids[3:],bb.image_shape)))
    if not np.array_equal(np.asarray(x),np.asarray(regrouped)):
        raise ValueError("noise changed when the same sample IDs were regrouped")
    prediction = bb.teacher.apply({"params": bb.weights}, x, jnp.ones(batch, jnp.int32), jnp.asarray(labels))
    array = np.asarray(prediction)
    if array.shape != (batch, *bb.image_shape) or not np.isfinite(array).all():
        raise ValueError(f"CIFAR checkpoint forward contract failed: {array.shape}")
    report = {"kind":"cifar10_model_check","status":"pass","batch":batch,
              "input_shape":list(x.shape),"output_shape":list(array.shape),**bb.summary}
    save(output, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("contract", "data", "model"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("implement-stage/cifar10_smoke.json"))
    parser.add_argument("--batch",type=int,default=10)
    args = parser.parse_args()
    cfg = config(args.config)
    report = (contract(cfg,args.output) if args.action=="contract" else
              data(cfg,args.output) if args.action=="data" else model(cfg,args.output,args.batch))
    print(args.output, report["status"])


if __name__ == "__main__":
    main()
