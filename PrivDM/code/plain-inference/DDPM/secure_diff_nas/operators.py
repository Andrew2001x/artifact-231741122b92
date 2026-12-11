"""Public operator specifications and their equivalent float and Q24 evaluators."""

import numpy as np


SILU = ("s_secant", "s_gate", "s_even")
EXP = ("e_secant", "e_bucket", "e_cubic")
RECIP = ("r_secant", "r_bucket", "r_residual")
NORM = ("g_gain", "g_secant", "g_quadratic")
Q = 1 << 24


def geometry(low, high, ratio):
    return np.geomspace(low, high, 1 + int(np.ceil(np.log(high / low) / np.log(ratio))))


def grid_spec(knots, values, left, right, mode, fun):
    """Coefficient rows for (-inf,k0), [k0,k1), ..., [km,inf)."""
    x = np.asarray(knots, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    mid = (x[1:] + x[:-1]) / 2
    if mode == "constant":
        middle = [[v] for v in fun(mid)]
    elif mode == "secant":
        slope = np.diff(y) / np.diff(x)
        middle = np.column_stack([y[:-1] - slope * x[:-1], slope])
    elif mode == "tangent":
        slope = -1 / mid**2
        middle = np.column_stack([1 / mid - slope * mid, slope])
    else:
        half = fun(mid)
        curve = 2 * (y[:-1] + y[1:] - 2 * half)
        middle = np.column_stack([x[:-1], 1 / np.diff(x), y[:-1], np.diff(y) - curve, curve])
    return {"kind": mode, "knots": x.tolist(), "coeff": np.vstack([left, middle, right]).tolist()}


def design(row_lengths, eps, vmax):
    """Only public collocation points are used. No evaluation samples are read here."""
    from scipy.optimize import nnls
    silu = lambda u: u / (1 + np.exp(-u))
    sx = np.array([-7., -4., -2., -1., 0., 1., 2., 4., 7.])
    sy = silu(sx)
    sy[[0, -1]] = [0., sx[-1]]
    s = {"s_secant": grid_spec(sx, sy, [0, 0], [0, 1], "secant", silu),
         "s_gate": {"kind": "gate", "radius": 3.0}}
    fit_x = np.linspace(-3, 3, 4097)
    features = fit_x**2 - 9
    c2 = np.dot(features, silu(fit_x) - 0.5 * fit_x - 1.5) / np.dot(features, features)
    s["s_even"] = {"kind": "even", "radius": 3., "c0": 1.5 - 9 * c2, "c2": c2}
    ex = np.array([-14., -9., -6., -4., -3., -2., -1.5, -1., -.5, -.25, 0.])
    ey = np.exp(ex)
    ey[0] = 0.
    s["e_secant"] = grid_spec(ex, ey, [0, 0], [1, 0], "secant", np.exp)
    s["e_secant"]["unit_clip"] = True
    bx = np.concatenate(([-14., -9., -6.], np.linspace(-4, 0, 33)))
    s["e_bucket"] = grid_spec(bx, np.exp(bx), [0], [1], "constant", np.exp)
    anchors = np.array([-14., -7., -4., -2.5, -1.5, -.7])
    x = np.linspace(-14, 0, 4097)
    basis = np.maximum(x[:, None] - anchors, 0)**3
    weights, _ = nnls(basis, np.exp(x))
    weights /= basis[-1] @ weights
    s["e_cubic"] = {"kind": "cubic", "anchors": anchors.tolist(), "weights": weights.tolist()}
    for b in row_lengths:
        for key, ratio, mode in (("r_secant",1.30,"secant"),("r_bucket",1.045,"constant"),
                                 ("r_residual",1.40,"tangent")):
            knots = geometry(1., b, ratio)
            tail = [0.] if mode != "constant" else []
            s[f"{key}_{b}"] = grid_spec(knots, 1/knots, [1., *tail], [1/b, *tail], mode, lambda x: 1/x)
    gain = lambda z: 1 / np.sqrt(z)
    for key, ratio, mode in (("g_gain",1.17,"constant"),("g_secant",1.65,"secant"),
                             ("g_quadratic",2.5,"quadratic")):
        # Place boundaries on the Q24 lattice before coefficient construction.
        knots = np.unique(np.rint(geometry(eps, vmax, ratio) * Q) / Q)
        def tail(z):
            if mode == "quadratic":
                return [0, 0, gain(z), 0, 0]
            return [gain(z), 0] if mode == "secant" else [gain(z)]
        s[key] = grid_spec(knots, gain(knots), tail(knots[0]), tail(knots[-1]), mode, gain)
    return s


class Arithmetic:
    def __init__(self, xp=np, fixed=False, parallel_lookup=False):
        self.xp = xp
        self.fixed = fixed
        self.parallel_lookup = parallel_lookup
        if fixed and xp is not np:
            raise ValueError("integer reference requires NumPy overflow checking")

    def encode(self, x):
        if not self.fixed:
            return self.xp.asarray(x, dtype=self.xp.float32)
        v = np.asarray(x, dtype=np.longdouble) * Q
        self.check(v)
        return (np.sign(v) * np.floor(np.abs(v) + .5)).astype(np.int64)

    @staticmethod
    def check(v):
        bound = np.ldexp(np.longdouble(1), 63)
        if np.any(~np.isfinite(v)) or np.any(v >= bound) or np.any(v < -bound):
            raise OverflowError("signed 64-bit intermediate exceeded")

    def decode(self, x):
        return np.asarray(x, dtype=np.float64) / (Q if self.fixed else 1)

    def mul(self, a, b):
        if self.fixed:
            self.check(np.asarray(a, np.longdouble) * b)
            return np.right_shift(np.multiply(a, b, dtype=np.int64), 24)
        return a * b

    def sum(self, x, axis):
        if self.fixed:
            self.check(np.sum(x.astype(np.longdouble), axis=axis, keepdims=True))
        return self.xp.sum(x, axis=axis, keepdims=True)

    def table(self, x, spec):
        xp = self.xp
        knots = self.encode(spec["knots"])
        if self.parallel_lookup:
            idx = xp.sum(x[...,None] >= knots, axis=-1, dtype=xp.int32)
        else:
            idx = xp.searchsorted(knots, x, side="right")
        coeff = self.encode(spec["coeff"])
        at = lambda j: coeff[:, j][idx]
        if spec["kind"] == "constant":
            return at(0)
        if spec["kind"] == "quadratic":
            u = self.mul(x-at(0), at(1))
            return at(2) + self.mul(u, at(3) + self.mul(u, at(4)))
        return at(0) + self.mul(x, at(1))

    def scalar(self, x, spec):
        xp = self.xp
        k = spec["kind"]
        z = self.encode
        if k == "gate":
            v = xp.clip(x+z(3), z(0), z(6))
            return self.mul(x, self.mul(v, z(1/6)))
        if k == "pow4":
            # The Softmax input was shifted by its row maximum and is nonpositive.
            base = xp.maximum(z(0), z(1) + self.mul(x, z(.25)))
            square = self.mul(base, base)
            return self.mul(square, square)
        if k == "even":
            u = xp.clip(x, z(-3), z(3))
            return (self.mul(u,z(.5)) + z(spec["c0"]) + self.mul(z(spec["c2"]),self.mul(u,u))
                    + xp.maximum(x-z(3), z(0)))
        if k == "cubic":
            out = xp.zeros_like(x)
            for a, w in zip(spec["anchors"], spec["weights"]):
                if w:
                    u = xp.maximum(x-z(a), z(0))
                    out = out + self.mul(z(w), self.mul(u,self.mul(u,u)))
            return xp.where(x >= z(0), z(1), out)
        value = self.table(x,spec)
        return xp.clip(value,z(0),z(1)) if spec.get("unit_clip") else value

    def softmax(self, logits, specs, exp_id, recip_id):
        b = logits.shape[-1]
        e = self.scalar(logits - self.xp.max(logits, axis=-1, keepdims=True), specs[exp_id])
        total = self.sum(e, -1)
        gain = self.table(total, specs[f"{recip_id}_{b}"])
        prob = self.mul(e, gain)
        if recip_id == "r_residual":
            residual = self.xp.maximum(self.encode(1)-self.mul(total,gain), self.encode(0))
            prob = prob + self.mul(residual, self.encode(1 / b))
        return prob

    def norm(self, x, spec, axes, n, eps, scale, bias):
        inv_n = self.encode(1/n)
        centered = x - self.mul(self.sum(x,axes), inv_n)
        var = self.mul(self.sum(self.mul(centered,centered),axes), inv_n) + self.encode(eps)
        return self.mul(self.mul(centered,self.table(var,spec)), scale) + bias
