"""Paired forward checks of integer nonlinear circuits on reserved training inputs."""
import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .cli import config
from .io import mnist, read, save, table
from .model import Backbone, Routes, noise, schedule
from .operators import Arithmetic


class IntegerCallbacks:
    """Keep the upstream FP32 tensor layers and execute the nonlinear DAGs on signed integers."""

    def __init__(self):
        self.arith = Arithmetic(fixed=True)

    def call(self, function, x, *args):
        def evaluate(*values):
            encoded = [self.arith.encode(np.asarray(v)) for v in values]
            return self.arith.decode(function(*encoded)).astype(np.float32)
        return jax.pure_callback(evaluate, jax.ShapeDtypeStruct(x.shape, jnp.float32), x, *args)

    def scalar(self, x, spec):
        return self.call(lambda v: self.arith.scalar(v, spec), x)

    def softmax(self, x, specs, exponential, reciprocal):
        return self.call(lambda v: self.arith.softmax(v, specs, exponential, reciprocal), x)

    def norm(self, x, spec, axes, size, epsilon, gain, bias):
        return self.call(lambda v, g, b: self.arith.norm(v, spec, axes, size, epsilon, g, b), x, gain, bias)


def main():
    cfg = config(Path("secure_diff_nas/configs/mnist_search.yaml"))
    root = Path(cfg["run_dir"])
    bb = Backbone(cfg)
    specs = read(root / "operator_coefficients.json")
    ids = np.load(root / "split_indices.npz")["calibration"][:4]
    raw, labels = mnist(cfg["asset_dir"])
    times, _ = schedule(cfg["steps"])
    t = times[[0, 7, 13, 19]]
    alpha = jnp.asarray(bb.alpha[t]).reshape(-1, 1, 1, 1)
    y = jnp.asarray(labels[ids], jnp.int32)
    x = jnp.sqrt(alpha) * (jnp.asarray(raw[ids, ..., None]) / 127.5 - 1) + jnp.sqrt(1 - alpha) * noise(9042, ids)
    exact = np.asarray(jax.jit(bb.teacher.apply)({"params": bb.weights}, x, t, y))
    upstream = importlib.import_module("flax_ddpm.diffusion")
    native_alpha = np.asarray(jnp.cumprod(1 - jnp.asarray(upstream.generate_cosine_schedule(1000), jnp.float32)))
    save(root / "precision_protocol.json", {
        "scope": "one paired noise prediction per image, FP32 tensor layers, application of Q24 to each complete nonlinear operator",
        "dataset": "training calibration", "sample_ids": ids.tolist(), "times": t.tolist(), "seed": 9042,
        "alpha_native_vs_driver_max_abs": float(np.max(np.abs(native_alpha - bb.alpha))),
        "selection": "all eight original global validation finalists, frozen choices unchanged",
    })
    rows = []
    for name in read(root / "global_validation_shortlist.json"):
        policy = read(root / "global" / name / "run.json")["policy"]
        outputs = []
        for fixed in (False, True):
            routes = Routes(specs, policy)
            if fixed: routes.ops = IntegerCallbacks()
            net = bb.model(routes)
            outputs.append(np.asarray(jax.jit(net.apply)({"params": bb.weights}, x, t, y)))
        fp, fx = outputs
        if not np.isfinite(fp).all() or not np.isfinite(fx).all(): raise FloatingPointError(name)
        rows.append({"name": name, "n": len(ids), "paired_mse": float(np.mean((fp-fx)**2)),
                     "paired_max_abs": float(np.max(np.abs(fp-fx))),
                     "fp32_teacher_mse": float(np.mean((fp-exact)**2)), "q24_operator_teacher_mse": float(np.mean((fx-exact)**2))})
        table(root / "precision_check.csv", rows)
        print(name, rows[-1], flush=True)


if __name__ == "__main__": main()
