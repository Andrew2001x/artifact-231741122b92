"""Trace the selected denoiser and verify every nonlinear route and table boundary."""
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from secure_diff_nas.all_approx import GRID, ROOT, cfg_data, checkpoint
from secure_diff_nas.io import read, save, sha
from secure_diff_nas.model import Backbone, Routes
from secure_diff_nas.operators import Arithmetic


def main():
    model = read(ROOT / "frozen.json")["model"]
    coeff = read(Path("results/operator_coefficients.json"))
    coeff["e_pow4"] = {"kind": "pow4"}
    policy = model["policy"]
    assert set(policy) == {"silu", "exp", "recip", "norm"} and "native" not in policy.values()
    bb = Backbone(cfg_data())
    routes = Routes(coeff, {"*": policy}, drop=model["drop"])
    routes.ops = Arithmetic(jnp, parallel_lookup=True)
    net = bb.model(routes, {"base_channels": model["width"], "num_res_blocks": model["depth"]})
    weights = checkpoint(model["checkpoint"])
    for ti in GRID:
        jax.eval_shape(lambda: net.apply({"params": weights}, jnp.zeros((1, 28, 28, 1)),
                                         jnp.array([ti]), jnp.array([0])))
    region_families = Counter((v["stage"], v["family"]) for v in routes.events.values())
    counts = Counter(v["family"] for v in routes.events.values())
    assert set(counts) == {"silu", "softmax", "groupnorm"} and all(counts.values())
    assert set(v["stage"] for v in routes.events.values()) == {"encoder", "middle", "decoder", "boundary"}
    widths = {e["shape"][-1] for e in routes.events.values() if e["family"] == "softmax"}
    for fixed in (False, True):
        old, new = Arithmetic(np, fixed), Arithmetic(np, fixed, True)
        for key in [policy["norm"], *[f'{policy["recip"]}_{w}' for w in sorted(widths)]]:
            spec = coeff[key]
            knots = old.encode(spec["knots"])
            if fixed:
                x = np.r_[knots-1, knots, knots+1]
            else:
                x = np.r_[np.nextafter(knots, -np.inf), knots, np.nextafter(knots, np.inf)]
            np.testing.assert_array_equal(old.table(x, spec), new.table(x, spec))
    sample = np.array([-9., -4., -3., -1., -.125, 0.], dtype=np.float32)
    np.testing.assert_allclose(Arithmetic().scalar(sample, coeff["e_pow4"]),
                               np.maximum(0., 1.+sample/4.)**4, rtol=1e-6, atol=1e-7)
    exported=Path("build/cipher-fixtures/all-approx")/model["checkpoint_sha256"]
    assert (exported/"checkpoint.sha256").read_text().strip()==sha(model["checkpoint"])
    descriptors=(exported/"index.txt").read_text().splitlines()
    elements=0
    with np.load(model["checkpoint"],allow_pickle=False) as pack:
        assert sorted(line.split()[0] for line in descriptors)==sorted(pack.files)
        for line in descriptors:
            key,filename,rank,*shape=line.split()
            tensor=pack[key]
            assert tensor.shape==tuple(map(int,shape)) and tensor.ndim==int(rank)
            # Decode the offline file layout to restore Flax output-channel-last kernels.
            if tensor.ndim==4:
                h,w,c,n=tensor.shape
                actual=np.fromfile(exported/filename,dtype="<i8").reshape(n,h,w,c).transpose(1,2,3,0)
            else:
                actual=np.fromfile(exported/filename,dtype="<i8").reshape(tensor.shape)
            scaled=tensor.astype(np.float64)*2**24
            expected=np.copysign(np.floor(np.abs(scaled)+.5),scaled).astype(np.int64)
            np.testing.assert_array_equal(actual,expected)
            elements+=tensor.size
    save(ROOT/"route_audit.json", dict(checkpoint_sha256=sha(model["checkpoint"]),
        timesteps=GRID.tolist(), policy=policy, calls_per_step=dict(counts),
        calls_five_steps={k:len(GRID)*v for k,v in counts.items()},
        by_region={r:{f:n for (s,f),n in region_families.items() if r==s}
                   for r in ("encoder","middle","decoder","boundary")},
        attention_columns=sorted(widths), table_knot_neighbors="FP32 and Q24 exactly equal",
        verified_q24_weight_tensors=len(descriptors),verified_q24_weight_elements=elements,
        sites=routes.events))
    print(dict(counts),flush=True)


if __name__ == "__main__":
    main()
