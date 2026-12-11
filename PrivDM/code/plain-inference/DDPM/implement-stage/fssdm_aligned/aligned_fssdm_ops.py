"""Differentiable real-valued counterparts of the corrected native FSSDM circuits.

Constants use the secure backend's Q24 rounding. Intermediate floating arithmetic
is intentionally differentiable; it does not claim bitwise fixed-point identity.
"""
import math
import jax
import jax.numpy as jnp

Q = 1 << 24


def c(value):
    return math.copysign(math.floor(abs(value)*Q+.5), value)/Q


def silu(x):
    z=jnp.where((x>=-6)&(x<0),x,jnp.where((x>=0)&(x<6),-x,0.))
    z2=z*z
    p=c(-.07402215)+c(.25967005)*z+c(.10894996)*z2+c(.01089919)*(z2*z)
    return jnp.where(x < -6,0.,jnp.where(x<0,p,jnp.where(x<6,x+p,x)))


def exponential(x):
    u=.5*x; u2=u*u; u4=u2*u2
    a0=1+c(.9736789799002139)*u
    a1=c(.4349844528710021)+c(.10637438059443326)*u
    a2=c(.013503439864618789)+c(.000682062067913879)*u
    y=a0+a1*u2+a2*u4
    return y*y


def reciprocal(x,cols):
    t=jnp.maximum(x,c(1e-6)); factor=jnp.ones_like(t)
    # Polynomial exponentials are not bounded above by one. Row width is
    # therefore not a denominator bound. Cover the positive signed-Q24 range
    # with a public fixed circuit; never branch on a secret iteration count.
    def body(_,state):
        t,factor=state
        choose=t>=2
        down=jnp.floor(factor*(Q/2))/Q
        return jnp.where(choose,.5*t,t),jnp.where(choose,down,factor)
    t,factor=jax.lax.fori_loop(0,38,body,(t,factor))
    r0=c(1.4081226750014004)+c(-.4766499506046734)*t
    return (r0*(2-t*r0))*factor


def softmax(x,axis=-1):
    if axis not in (-1,x.ndim-1):raise ValueError('native attention normalizes the last axis')
    e=exponential(x-jnp.max(x,axis=-1,keepdims=True))
    return e*reciprocal(e.sum(axis=-1,keepdims=True),x.shape[-1])


def norm_gain(variance,epsilon):
    # GroupNorm has already added epsilon. Align this public constant as well.
    v=jnp.maximum(variance+(c(epsilon)-epsilon),1/Q)
    def body(j,state):
        u,factor=state; shift=24-j
        selected=v>=(jnp.exp2(j.astype(jnp.float32))-1)/Q
        scale=jnp.exp2(shift.astype(jnp.float32))
        # Quantize the public range scaling, as native_gain does.
        gain=jnp.floor(jnp.sqrt(scale)*Q+.5)/Q
        return jnp.where(selected,v*scale,u),jnp.where(selected,gain,factor)
    u,factor=jax.lax.fori_loop(1,49,body,(v*Q,jnp.full_like(v,4096.)))
    z=u-1; z2=z*z
    r=1-.5*z+.375*z2-.3125*(z2*z)
    for _ in range(2):r=(.5*r)*(3-u*(r*r))
    return jnp.minimum(r*factor,c(1/math.sqrt(epsilon)))
