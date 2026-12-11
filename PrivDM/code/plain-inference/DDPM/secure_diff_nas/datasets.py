"""Dataset contracts shared by training, sampling, and evaluation code."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    image_size: int
    channels: int
    num_classes: int
    train_size: int
    test_size: int

    @property
    def image_shape(self):
        return (self.image_size, self.image_size, self.channels)

    def to_dict(self):
        return {**asdict(self), "image_shape": list(self.image_shape)}


_DEFAULTS = {
    "mnist": DatasetSpec("mnist", 28, 1, 10, 60000, 10000),
    "cifar10": DatasetSpec("cifar10", 32, 3, 10, 50000, 10000),
}


def dataset_spec(cfg):
    name = str(cfg.get("dataset", "mnist")).lower().replace("-", "")
    if name not in _DEFAULTS:
        raise ValueError(f"unsupported dataset {name!r}; expected one of {sorted(_DEFAULTS)}")
    default = _DEFAULTS[name]
    spec = DatasetSpec(
        name=name,
        image_size=int(cfg.get("image_size", default.image_size)),
        channels=int(cfg.get("img_channels", default.channels)),
        num_classes=int(cfg.get("num_classes", default.num_classes)),
        train_size=int(cfg.get("train_size", default.train_size)),
        test_size=int(cfg.get("test_size", default.test_size)),
    )
    if spec.image_size <= 0 or spec.channels <= 0 or spec.num_classes <= 1:
        raise ValueError(f"invalid dataset specification: {spec}")
    return spec


def model_parameters(cfg):
    """Return checkpoint-relevant U-Net arguments without importing JAX/Flax."""
    spec = dataset_spec(cfg)
    model = cfg.get("model", {})
    defaults = {
        "base_channels": 32,
        "channel_mults": (1, 2, 4),
        "num_res_blocks": 2,
        "time_emb_dim": 128,
        "num_groups": 8,
        "dropout": 0.0,
        "attention_resolutions": (1,),
    }
    values = {key: model.get(key, value) for key, value in defaults.items()}
    values["channel_mults"] = tuple(int(v) for v in values["channel_mults"])
    values["attention_resolutions"] = tuple(int(v) for v in values["attention_resolutions"])
    values.update(img_channels=spec.channels, num_classes=spec.num_classes, norm="gn")
    if values["base_channels"] % values["num_groups"]:
        raise ValueError("base_channels must be divisible by num_groups")
    return values


def dataset_root(cfg):
    explicit = cfg.get("dataset_root")
    if explicit:
        return Path(explicit)
    spec = dataset_spec(cfg)
    base = Path(cfg["asset_dir"])
    return base / ("cifar-10-batches-py" if spec.name == "cifar10" else "")


def _cifar_batch(path):
    with Path(path).open("rb") as handle:
        record = pickle.load(handle, encoding="bytes")
    data = record.get(b"data", record.get("data"))
    labels = record.get(b"labels", record.get("labels"))
    if data is None or labels is None:
        raise ValueError(f"missing CIFAR data/labels fields in {path}")
    data = np.asarray(data, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64)
    if data.ndim != 2 or data.shape[1] != 3072 or len(data) != len(labels):
        raise ValueError(f"invalid CIFAR-10 batch shape in {path}: {data.shape}, {labels.shape}")
    images = data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), labels


def cifar10(root, split="train"):
    root = Path(root)
    nested = root / "cifar-10-batches-py"
    if nested.is_dir():
        root = nested
    names = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"CIFAR-10 Python batches not found under {root}: missing {missing}. "
            "Extract cifar-10-python.tar.gz so this directory contains data_batch_1..5 and test_batch."
        )
    batches = [_cifar_batch(root / name) for name in names]
    images = np.concatenate([batch[0] for batch in batches])
    labels = np.concatenate([batch[1] for batch in batches])
    if images.shape[1:] != (32, 32, 3) or np.any((labels < 0) | (labels >= 10)):
        raise ValueError(f"invalid CIFAR-10 contents: {images.shape}, label range {labels.min()}..{labels.max()}")
    return images, labels


def load_dataset(cfg, split="train", strict=None):
    """Return NHWC uint8 images and int64 labels for every supported dataset."""
    spec = dataset_spec(cfg)
    if spec.name == "cifar10":
        images, labels = cifar10(dataset_root(cfg), split)
    else:
        from .io import mnist
        images, labels = mnist(cfg["asset_dir"], split)
        images = images[..., None]
        labels = labels.astype(np.int64, copy=False)
    expected = spec.train_size if split == "train" else spec.test_size
    strict = bool(cfg.get("strict_dataset_size", True)) if strict is None else strict
    if strict and len(images) != expected:
        raise ValueError(f"{spec.name} {split} contains {len(images)} examples; expected {expected}")
    if images.dtype != np.uint8 or images.shape[1:] != spec.image_shape or len(images) != len(labels):
        raise ValueError(f"dataset contract mismatch: images={images.shape}/{images.dtype}, labels={labels.shape}")
    return images, labels


def stratified_splits(labels, cfg):
    """Create disjoint, deterministic development splits and leave the rest for fitting."""
    spec = dataset_spec(cfg)
    labels = np.asarray(labels)
    rng = np.random.default_rng(int(cfg["seed"]))
    groups = [rng.permutation(np.flatnonzero(labels == c)).tolist() for c in range(spec.num_classes)]
    result = {}
    requested = ("calibration", "pilot", "architecture_fit", "selection_holdout") \
        if "architecture_fit" in cfg or "selection_holdout" in cfg \
        else ("calibration", "pilot", "validation")
    for name in requested:
        count = int(cfg[name])
        chosen = []
        for i in range(count):
            group = groups[i % spec.num_classes]
            if not group:
                raise ValueError(f"class {i % spec.num_classes} is exhausted while building {name}")
            chosen.append(group.pop())
        result[name] = np.asarray(chosen, dtype=np.int32)
    result["classifier_train"] = np.asarray(sorted(v for group in groups for v in group), dtype=np.int32)
    merged = np.concatenate(list(result.values()))
    if len(np.unique(merged)) != len(merged):
        raise AssertionError("dataset partitions overlap")
    return result


def normalize_for_model(images):
    images = np.asarray(images)
    return images.astype(np.float32) / 127.5 - 1.0


def normalize_for_metrics(images):
    images = np.asarray(images)
    return images.astype(np.float32) / 255.0


def generation_plan(cfg, split, reference_indices=None, count=None):
    """Separate real-reference membership from generated sample/noise identity."""
    spec = dataset_spec(cfg)
    if split not in ("pilot", "architecture_fit", "selection_holdout", "validation", "test"):
        raise ValueError(f"unsupported generation split {split!r}")
    if reference_indices is None:
        if split != "test":
            raise ValueError("development generation requires explicit reference_indices")
        reference_indices = np.arange(spec.test_size, dtype=np.int32)
    else:
        reference_indices = np.asarray(reference_indices, dtype=np.int32)
    if count is None:
        count = int(cfg.get("final_n", spec.test_size)) if split == "test" else len(reference_indices)
    count = int(count)
    if count <= 0 or count >= 2**32:
        raise ValueError(f"generation count must fit positive uint32 IDs, got {count}")
    offsets={"pilot":0,"architecture_fit":500_000_000,"selection_holdout":1_000_000_000,
             "validation":1_000_000_000,"test":2_000_000_000}
    if offsets[split]+count>=2**32: raise ValueError("split-specific generation IDs exceed uint32")
    ids = np.arange(offsets[split],offsets[split]+count, dtype=np.uint32)
    labels = (np.arange(count, dtype=np.int64) % spec.num_classes).astype(np.int32)
    if len(np.unique(reference_indices)) != len(reference_indices):
        raise ValueError("reference_indices must not contain duplicates")
    return {
        "generation_ids": ids,
        "labels": labels,
        "reference_indices": reference_indices,
    }


def validate_cifar_config(cfg):
    spec = dataset_spec(cfg)
    if spec.name != "cifar10":
        raise ValueError(f"CIFAR-10 entry point received dataset={spec.name!r}")
    expected_spec=DatasetSpec("cifar10",32,3,10,50000,10000)
    if spec!=expected_spec:
        raise ValueError(f"CIFAR-10 dataset profile differs: got {spec}, expected {expected_spec}")
    model = cfg.get("model", {})
    required = {
        "base_channels": 128,
        "channel_mults": [1, 2, 2, 2],
        "num_res_blocks": 2,
        "time_emb_dim": 512,
        "num_groups": 16,
        "dropout": 0.1,
        "attention_resolutions": [1],
    }
    mismatch = {key:(model.get(key),value) for key,value in required.items() if model.get(key)!=value}
    if mismatch:
        raise ValueError(f"CIFAR-10 model config differs from the declared profile: {mismatch}")
    required_splits={"calibration":500,"pilot":500,"architecture_fit":2500,"selection_holdout":2500}
    split_mismatch={key:(cfg.get(key),value) for key,value in required_splits.items() if cfg.get(key)!=value}
    if split_mismatch:
        raise ValueError(f"CIFAR-10 split config differs from the declared profile: {split_mismatch}")
    required_schedule={"diffusion_steps":1000,"beta_start":0.0001,"beta_end":0.02,
                       "schedule_indexing":"one_based","student_timesteps":[801,601,401,201,1],
                       "ddim_eta":0.0,"clip_x0":True}
    schedule_mismatch={key:(cfg.get(key),value) for key,value in required_schedule.items() if cfg.get(key)!=value}
    if schedule_mismatch:
        raise ValueError(f"CIFAR-10 diffusion config differs from the declared profile: {schedule_mismatch}")
    checkpoint = Path(cfg.get("teacher_checkpoint", ""))
    digest = str(cfg.get("release_sha256", ""))
    return {
        "dataset": spec.to_dict(),
        "dataset_root": str(dataset_root(cfg)),
        "model": model,
        "ddim_steps": int(cfg["steps"]),
        "diffusion_schedule": str(cfg["diffusion_schedule"]),
        "student_timesteps": list(cfg["student_timesteps"]),
        "row_lengths_expected_until_profile": list(cfg["row_lengths"]),
        "checkpoint": str(checkpoint),
        "checkpoint_present": checkpoint.is_file(),
        "checkpoint_digest_configured": len(digest) == 64,
        "secure_backend": "unsupported_until_rgb_q24_and_authenticated_receipts_pass",
    }


def require_secure_backend(cfg):
    """Reject CIFAR secure-cost search until a dataset-matched correctness receipt exists."""
    spec=dataset_spec(cfg)
    if spec.name!="cifar10": return
    path=Path(cfg.get("secure_backend_manifest",""))
    if not path.is_file():
        raise RuntimeError(f"CIFAR secure search is disabled until this manifest exists: {path}")
    record=json.loads(path.read_text(encoding="utf-8"))
    required={"dataset":"cifar10","image_shape":[32,32,3],"output_elements":3072,
              "q24_full_output_equal":True,"authenticated_receipts_pass":True}
    mismatch={key:(record.get(key),value) for key,value in required.items() if record.get(key)!=value}
    if mismatch: raise RuntimeError(f"CIFAR secure backend manifest is not acceptable: {mismatch}")
