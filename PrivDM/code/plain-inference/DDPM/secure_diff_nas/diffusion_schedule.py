"""Single-source diffusion schedule manifests for float, Q24 and FSS paths."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def build(cfg):
    count = int(cfg.get("diffusion_steps", 1000))
    beta = np.linspace(float(cfg["beta_start"]), float(cfg["beta_end"]), count, dtype=np.float64)
    alpha_bar = np.concatenate(([1.0], np.cumprod(1.0 - beta)))
    record = {
        "kind": "linear_beta_ddim_schedule",
        "indexing": "one_based_with_alpha_bar_zero",
        "diffusion_steps": count,
        "beta_start": float(beta[0]),
        "beta_end": float(beta[-1]),
        "beta": beta.tolist(),
        "alpha_bar": alpha_bar.tolist(),
        "teacher_timesteps": list(map(int, cfg["teacher_timesteps"])),
        "student_timesteps": list(map(int, cfg["student_timesteps"])),
        "eta": float(cfg["ddim_eta"]),
        "clip_x0": bool(cfg["clip_x0"]),
    }
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    record["schedule_sha256"] = hashlib.sha256(payload).hexdigest()
    return record


def write(cfg, path=None):
    path = Path(path or cfg["diffusion_schedule"])
    record = build(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return record


def load(cfg, create=False):
    path = Path(cfg["diffusion_schedule"])
    if create and not path.is_file():
        write(cfg, path)
    if not path.is_file():
        raise FileNotFoundError(f"generate and freeze the diffusion schedule first: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = build(cfg)
    if record != expected:
        raise ValueError(f"diffusion schedule differs from the configured frozen schedule: {path}")
    return record


def main():
    from .cli import config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = config(args.config)
    record = write(cfg, args.output)
    print(record["schedule_sha256"])


if __name__ == "__main__":
    main()
