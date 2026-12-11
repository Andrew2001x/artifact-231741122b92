"""Count proposed scalar gates. A comparison returns an unscaled arithmetic bit."""

from dataclasses import dataclass, asdict
from functools import lru_cache
from math import ceil, log2

from .operators import geometry


@dataclass(frozen=True)
class Gates:
    products: int = 0
    shifts: int = 0
    comparisons: int = 0
    squares: int = 0       # subset of products
    selects: int = 0       # subset of products
    public_scaled: int = 0  # subset of shifts
    depth: int = 0         # conservative serial layers of abstract primitives

    def repeat(self,n):
        values = asdict(self)
        return Gates(**{k:(v if k=="depth" else n*v) for k,v in values.items()})

    def then(self,g):
        return Gates(**{k:v+getattr(g,k) for k,v in asdict(self).items()})

    def vector(self):
        return self.products, self.shifts, self.comparisons


@lru_cache(maxsize=None)
def scalar_cost(key, eps, vmax, b=None):
    if key == "s_secant": return Gates(1,1,9,depth=3)
    if key == "s_gate": return Gates(3,2,2,selects=2,public_scaled=1,depth=5)
    if key == "s_even": return Gates(3,3,2,squares=1,selects=2,public_scaled=2,depth=5)
    if key == "e_secant": return Gates(3,1,13,selects=2,depth=5)
    if key == "e_bucket": return Gates(comparisons=36,depth=1)
    # Public quarter-scale, one clipped positive part, then two scaled squares.
    if key == "e_pow4": return Gates(3,3,1,squares=2,selects=1,public_scaled=1,depth=7)
    # All six anchors are budgeted before fitting. The evaluator skips zero coefficients.
    if key == "e_cubic": return Gates(19,18,7,squares=6,selects=7,public_scaled=6,depth=9)
    if key.startswith("r_"):
        ratio={"r_secant":1.30,"r_bucket":1.045,"r_residual":1.40}[key]
        n=len(geometry(1.,b,ratio))
        return Gates(comparisons=n,depth=1) if key=="r_bucket" else Gates(1,1,n,depth=3)
    ratio={"g_gain":1.17,"g_secant":1.65,"g_quadratic":2.5}[key]
    # Rounding to Q24 may merge very close knots for the smallest variances.
    import numpy as np
    n=len(np.unique(np.rint(geometry(eps,vmax,ratio)*2**24)))
    if key=="g_gain": return Gates(comparisons=n,depth=1)
    return Gates(1,1,n,depth=3) if key=="g_secant" else Gates(3,3,n,depth=7)


@lru_cache(maxsize=None)
def operator_cost(family, choice, a, b, eps, vmax):
    n=a*b
    if family in ("silu","exp"):
        return scalar_cost(choice,eps,vmax).repeat(n)
    if family=="softmax":
        exp,recip=choice
        row=Gates(b-1,0,b-1,selects=b-1,depth=2*ceil(log2(b)))
        row=row.then(scalar_cost(exp,eps,vmax).repeat(b)).then(scalar_cost(recip,eps,vmax,b))
        if recip=="r_residual":
            # Output products and the D*gain product occur in the same layer.
            row=row.then(Gates(b+2,b+2,1,selects=1,public_scaled=1,depth=5))
        else:
            row=row.then(Gates(b,b,depth=2))
        return row.repeat(a)
    # Mean scaling, squares, variance scaling, gain, normalize, private affine.
    row=Gates(b,b+2,squares=b,public_scaled=2,depth=4)
    return row.then(scalar_cost(choice,eps,vmax)).then(Gates(2*b,2*b,depth=4)).repeat(a)


def reference(family,a,b):
    n=a*b
    if family=="silu": return (5*n,9*n,2*n)
    if family=="exp": return (9*n,9*n,0)
    if family=="softmax": return (a*(11*b+3),a*(10*b+3),a*(b-1+ceil(log2(b))))
    return (2*n+114*a,2*n+40*a,50*a)
