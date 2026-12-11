"""Formal CIFAR-10 M0 GPU and secure-capacity gates."""

import argparse
from pathlib import Path
import time

import numpy as np

from .cli import config
from .datasets import load_dataset, normalize_for_model, require_secure_backend, validate_cifar_config
from .diffusion_schedule import load as load_diffusion_schedule
from .io import read, save, sha


def architecture(cfg, output):
    validate_cifar_config(cfg)
    schedule = load_diffusion_schedule(cfg)
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict
    from .model import Backbone, Routes, noise

    started = time.monotonic()
    backbone = Backbone(cfg, require_checkpoint=False)
    labels = jnp.asarray([0], dtype=jnp.int32)
    timestep = jnp.asarray([cfg["student_timesteps"][0]], dtype=jnp.int32)
    x = noise(int(cfg["seed"]), np.asarray([0], np.uint32), backbone.image_shape)
    params = backbone.teacher.init(jax.random.PRNGKey(int(cfg["seed"])), x, timestep, labels)["params"]

    def objective(weights):
        prediction = backbone.teacher.apply({"params": weights}, x, timestep, labels, deterministic=True)
        return jnp.mean(jnp.square(prediction))

    value, gradients = jax.jit(jax.value_and_grad(objective))(params)
    prediction = backbone.teacher.apply({"params": params}, x, timestep, labels, deterministic=True)
    if prediction.shape != (1, 32, 32, 3) or not np.isfinite(np.asarray(prediction)).all():
        raise ValueError(f"formal RGB forward contract failed: {prediction.shape}")
    gradient_norm = float(np.sqrt(sum(float(jnp.sum(v * v)) for v in jax.tree_util.tree_leaves(gradients))))
    if not np.isfinite(gradient_norm) or gradient_norm <= 0:
        raise ValueError(f"formal RGB backward contract failed: {gradient_norm}")

    routes = Routes({}, {})
    routed = backbone.model(routes)
    routed.apply({"params": params}, x, timestep, labels, deterministic=True)
    events = routes.events
    attentions = [row for row in events.values() if row["family"] == "softmax"]
    row_lengths = sorted(int(row["shape"][-1]) for row in attentions)
    if row_lengths != [16, 256, 256, 256, 256, 256]:
        raise ValueError(f"formal attention profile differs: {row_lengths}")
    flat = flatten_dict(params)
    profile = {
        "kind": "cifar10_formal_profile",
        "dataset": "cifar10",
        "image_shape": [32, 32, 3],
        "output_elements": 3072,
        "model": cfg["model"],
        "parameter_elements": int(sum(value.size for value in flat.values())),
        "attention_blocks_per_step": len(attentions),
        "attention_row_lengths_per_step": row_lengths,
        "five_step_attention_calls": {"256": 25, "16": 5},
        "nonlinear_sites": events,
        "schedule_sha256": schedule["schedule_sha256"],
        "source_sha256": backbone.summary["unet_source_sha256"],
    }
    profile_path = Path(cfg["profile_manifest"])
    save(profile_path, profile)
    report = {
        "kind": "cifar10_m0_architecture",
        "status": "pass",
        "forward_shape": list(prediction.shape),
        "loss": float(value),
        "gradient_norm": gradient_norm,
        "profile": str(profile_path),
        "profile_sha256": sha(profile_path),
        "elapsed_seconds": time.monotonic() - started,
        **backbone.summary,
    }
    save(output, report)
    return report


def overfit(cfg, output, updates=64, batch=16):
    validate_cifar_config(cfg)
    import jax
    import jax.numpy as jnp
    import optax
    from .model import Backbone

    images, labels = load_dataset(cfg, "train")
    with np.load(cfg["split_indices"]) as splits:
        ids = splits["classifier_train"][:128]
    x0 = jnp.asarray(normalize_for_model(images[ids]))
    y = jnp.asarray(labels[ids], dtype=jnp.int32)
    backbone = Backbone(cfg, require_checkpoint=False)
    params = backbone.teacher.init(jax.random.PRNGKey(3341), x0[:1], jnp.ones(1, jnp.int32), y[:1])["params"]
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(2e-4))
    state = optimizer.init(params)
    key = jax.random.PRNGKey(735193)
    fixed_t = jax.random.randint(jax.random.fold_in(key, 0), (128,), 1, 1001)
    fixed_noise = jax.random.normal(jax.random.fold_in(key, 1), x0.shape)
    alpha = jnp.asarray(backbone.alpha)[fixed_t, None, None, None]
    noised = jnp.sqrt(alpha) * x0 + jnp.sqrt(1 - alpha) * fixed_noise

    @jax.jit
    def step(weights, opt_state, indexes):
        def loss_fn(value):
            guess = backbone.teacher.apply({"params": value}, noised[indexes], fixed_t[indexes], y[indexes],
                                           deterministic=True)
            return jnp.mean(jnp.square(guess - fixed_noise[indexes]))
        loss, grad = jax.value_and_grad(loss_fn)(weights)
        changes, opt_state = optimizer.update(grad, opt_state, weights)
        return optax.apply_updates(weights, changes), opt_state, loss

    losses = []
    for update in range(int(updates)):
        offset = (update * batch) % 128
        indexes = jnp.asarray((np.arange(batch) + offset) % 128)
        params, state, loss = step(params, state, indexes)
        losses.append(float(loss))
    first = float(np.mean(losses[: min(8, len(losses))]))
    last = float(np.mean(losses[-min(8, len(losses)) :]))
    if not np.isfinite(losses).all() or last >= first:
        raise ValueError(f"128-image overfit loss did not decrease: {first} -> {last}")
    report = {"kind": "cifar10_m0_overfit", "status": "pass", "images": 128,
              "updates": int(updates), "batch": int(batch), "initial_loss": first, "final_loss": last}
    save(output, report)
    return report


def secure_capacity(cfg, output):
    require_secure_backend(cfg)
    record = read(cfg["secure_backend_manifest"])
    from .cifar10_receipts import validate_manifest
    validate_manifest(cfg,record)
    profile = Path(cfg["profile_manifest"])
    schedule = Path(cfg["diffusion_schedule"])
    expected = {"profile_sha256": sha(profile), "schedule_sha256": read(schedule)["schedule_sha256"]}
    mismatch = {key: (record.get(key), value) for key, value in expected.items() if record.get(key) != value}
    if mismatch:
        raise RuntimeError(f"secure capacity receipt is not bound to the formal manifests: {mismatch}")
    result={"kind": "cifar10_m0_secure_capacity", "status": "pass", **record}
    save(output,result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("architecture", "overfit", "secure-capacity"))
    parser.add_argument("--config", type=Path, default=Path("secure_diff_nas/configs/cifar10_search.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    cfg = config(args.config)
    if args.action == "architecture":
        report = architecture(cfg, args.output)
    elif args.action == "overfit":
        report = overfit(cfg, args.output, args.updates, args.batch)
    else:
        report = secure_capacity(cfg, args.output)
    print(args.output, report.get("status", "pass"))


if __name__ == "__main__":
    main()
