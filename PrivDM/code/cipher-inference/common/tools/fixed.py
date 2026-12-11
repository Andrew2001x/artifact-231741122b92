"""Independent signed-ring reference for the released and frozen nonlinear circuits."""
import json
import os
from pathlib import Path

import numpy as np

from secure_diff_nas.operators import Arithmetic

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'models.json').is_file()) / 'code/plain-inference/DDPM'
OPS = Arithmetic(fixed=True)
if os.environ.get('FDM_CONFIG'):
    from secure_diff_nas.cli import config
    _config=config(Path(os.environ['FDM_CONFIG']))
else:
    _config={}
TABLES = json.loads((ROOT / _config.get('operator_coefficients','results/operator_coefficients.json')).read_text())
TABLES["e_pow4"] = {"kind":"pow4"}
Q = 1 << 24


def enc(x):
    return OPS.encode(x)


def mul(a, b):
    # SHARK truncates the signed low 64-bit product after arithmetic in the ring.
    return np.right_shift(np.multiply(a, b, dtype=np.int64), 24)


def scale(x, v):
    return mul(x, enc(v))


def activation(x, kind):
    if kind == "s_relu":
        return np.maximum(x, 0)
    if kind == "s_half":
        return scale(x, .5)
    if kind != "native":
        return OPS.scalar(x, TABLES[kind])
    z = np.where((x >= -6 * Q) & (x < 0), x, np.where((x >= 0) & (x < 6 * Q), -x, 0))
    z2 = mul(z, z)
    poly = enc(-0.07402215) + scale(z, .25967005) + scale(z2, .10894996) + scale(mul(z2, z), .01089919)
    return np.where(x < -6*Q, 0, np.where(x < 0, poly, np.where(x < 6*Q, x + poly, x)))


def exponential(x, kind):
    if kind != "native":
        return OPS.scalar(x, TABLES[kind])
    u = scale(x, .5)
    u2 = mul(u, u)
    u4 = mul(u2, u2)
    a0 = Q + scale(u, .9736789799002139)
    a1 = enc(.4349844528710021) + scale(u, .10637438059443326)
    a2 = enc(.013503439864618789) + scale(u, .000682062067913879)
    y = a0 + mul(a1, u2) + mul(a2, u4)
    return mul(y, y)


def reciprocal(x, cols, kind):
    if kind != "native":
        return OPS.table(x, TABLES[f"{kind}_{cols}"])
    t = np.maximum(x, enc(1e-6))
    factor = np.full_like(t, Q)
    upper = cols
    while upper > 2:
        select = t >= 2*Q
        factor = np.where(select, scale(factor, .5), factor)
        t = np.where(select, scale(t, .5), t)
        upper /= 2
    r0 = enc(1.4081226750014004) + scale(t, -.4766499506046734)
    return mul(mul(r0, 2*Q - mul(t, r0)), factor)


def softmax(x, kind, exp_kind="e_secant"):
    if exp_kind in ("e_center1", "e_center2"):
        width = x.shape[-1]
        if (exp_kind, kind) == ("e_center1", "r_width"):
            bounded = np.clip(x, -Q, Q)
            centered = bounded - scale(bounded.sum(axis=-1, keepdims=True), 1 / width)
            return scale(Q + scale(centered, .5), 1 / width)
        u = x - scale(x.sum(axis=-1, keepdims=True), 1 / width)
        weights = Q + u
        if (exp_kind, kind) != ("e_center2", "r_meansec"):
            raise ValueError((exp_kind, kind))
        weights = weights + scale(mul(u, u), .5)
        mean = scale(weights.sum(axis=-1, keepdims=True), 1 / width)
        return mul(weights, scale(reciprocal(mean, width, "r_secant"), 1 / width))
    if kind != "native":
        return OPS.softmax(x, TABLES, exp_kind, kind)
    e = exponential(x - x.max(axis=-1, keepdims=True), kind)
    return mul(e, reciprocal(e.sum(axis=-1, keepdims=True), x.shape[-1], kind))


def native_gain(variance,epsilon=1e-6,correct_scale=False):
    v = np.maximum(variance, 1)
    u = v * Q
    factor=np.full_like(v,enc(4096))
    for j in range(1, 49):
        shift = 24 - j
        shifted = v << shift if shift >= 0 else v >> -shift
        u = np.where(v >= (1 << j) - 1, shifted, u)
        factor=np.where(v >= (1 << j)-1,enc(2.**(shift/2)),factor)
    z = u - Q
    z2 = mul(z, z)
    r = Q - scale(z, .5) + scale(z2, .375) - scale(mul(z2, z), .3125)
    for _ in range(2):
        r = mul(scale(r, .5), 3*Q - mul(u, mul(r, r)))
    # The released approx_inv_std_from_var applies this final scale literally.
    return np.minimum(mul(r,factor) if correct_scale else scale(r,4096), enc(1 / np.sqrt(epsilon)))


def normalize(x, kind, gain=None, bias=None, groups=8, epsilon=1e-6,correct_scale=False):
    h, w, c = x.shape
    v = x.reshape(h, w, groups, c // groups)
    axes = (0, 1, 3)
    factor = 1 / (h * w * c // groups)
    centered = v - scale(v.sum(axis=axes, keepdims=True), factor)
    variance = scale(mul(centered, centered).sum(axis=axes, keepdims=True), factor) + enc(epsilon)
    inv = native_gain(variance,epsilon,correct_scale) if kind == "native" else OPS.table(variance, TABLES[kind])
    core = mul(centered, inv).reshape(x.shape)
    return core if gain is None else mul(core, gain) + bias


def operator_fixture(folder, op, variant, h, w, c, cols, seed, reference=True):
    rng = np.random.default_rng(seed)
    shape = (h, w, c)
    gain = enc(rng.uniform(.75, 1.25, c))
    bias = enc(rng.uniform(-.1, .1, c))
    if op in ("exp", "softmax"):
        logits = rng.normal(0, 1.8, (h, w))
        x = enc(logits if op == "softmax" else logits - logits.max(axis=1, keepdims=True))
        if reference:
            if op == "exp":
                expected = exponential(x, variant)
            elif "-" in variant:
                exp, recip = variant.split("-", 1)
                expected = softmax(x, recip, exp)
            else:
                expected = softmax(x, variant)
    elif op == "recip":
        x = enc(rng.uniform(1, cols, h*w*c))
        if reference: expected = reciprocal(x, cols, variant)
    else:
        x = enc(rng.normal(0, 1.5, shape))
        if not reference:
            pass
        elif op == "calibrate":
            expected = ((x >= 0).astype(np.int64) if variant == "nonnegative" else
                        mul(x,x) if variant=='square' else scale(x,.3) if variant=='fraction' else x)
            if variant=='matmul': expected=(x.reshape(4,4)@x.reshape(4,4))>>24
            if variant=='conv': expected=(x.reshape(4,2)@x.reshape(-1)[:4].reshape(2,2).T)>>24
            if variant in ('conv3','conv3_down'):
                from matched_reference import conv_q
                kernel=x.reshape(-1)[np.arange(36)%x.size].reshape(2,3,3,2).transpose(1,2,3,0)
                expected=conv_q(x,kernel,np.zeros(2,np.int64),'down' if variant=='conv3_down' else 'normal',modern=True)
        elif op == "silu":
            expected = activation(x, variant)
        else:
            affine = op == "norm_affine"
            cifar=_config.get('dataset')=='cifar10'
            expected = normalize(x, variant, gain if affine else None, bias if affine else None,
                                 groups=int(_config.get('model',{}).get('num_groups',8)),
                                 epsilon=float(_config.get('group_epsilon',1e-6)),correct_scale=cifar)
    values = [("input", x), ("gain", gain), ("bias", bias)]
    if reference: values.append(("expected",expected))
    for key, a in values:
        np.asarray(a, dtype="<i8").tofile(folder / (key + ".i64"))
