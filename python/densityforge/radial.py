"""Radial interpolation and the constrained radial reshaping problems."""
import jax
import jax.numpy as jnp

TINY = 1e-200


def safe_log(x):
    return jnp.log(jnp.maximum(x, TINY))


def interp_log(log_w, d, rcut):
    """Evaluate log w at distances d; log_w holds values at x = 1/n .. 1.

    Cubic Hermite in x with centred slopes: C1, exact for quadratics, so both
    exp(-a r) and constants are reproduced.  Linear in x beyond the last node.
    """
    n = log_w.shape[-1]
    slope = jnp.concatenate([
        (-3 * log_w[..., :1] + 4 * log_w[..., 1:2] - log_w[..., 2:3]) / 2,
        (log_w[..., 2:] - log_w[..., :-2]) / 2,
        (3 * log_w[..., -1:] - 4 * log_w[..., -2:-1] + log_w[..., -3:-2]) / 2], axis=-1)
    s = jnp.sqrt(d / rcut) * n - 1.0
    i = jnp.clip(jnp.floor(s), 0, n - 2).astype(int)
    t = jnp.minimum(s - i, 1.0)
    y0, y1, m0, m1 = log_w[i], log_w[i + 1], slope[i], slope[i + 1]
    t2, t3 = t * t, t * t * t
    value = ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0
             + (3 * t2 - 2 * t3) * y1 + (t3 - t2) * m1)
    return value + jnp.maximum(s - (n - 1), 0.0) * slope[-1]


def _clip_decay(raw, decay):
    """x_k = min(raw_k, x_{k-1} * decay_k), via a cumulative minimum."""
    envelope = jnp.cumprod(decay)
    return envelope * jax.lax.cummin(raw / envelope)


def _capped(base, a, decay):
    return _clip_decay(base + a * jnp.sqrt(jnp.maximum(base, TINY)), decay)


def _solve_coefficient(base, decay, w, target):
    """Root of integral(capped(a)) = target.

    The integral is concave, increasing and piecewise linear in a, so Newton
    from a = 0 approaches the root monotonically and terminates.
    """
    value_and_slope = jax.value_and_grad(lambda a: w @ _capped(base, a, decay))

    def body(state):
        a, _, k = state
        value, slope = value_and_slope(a)
        step = (target - value) / slope
        return a + step, jnp.abs(target - value), k + 1

    def cond(state):
        _, residual, k = state
        return (residual > 1e-13 * target) & (k < 60)

    a, _, _ = jax.lax.while_loop(cond, body, (0.0, jnp.inf, 0))
    return a, value_and_slope(a)[1]


def cap_decay(base, decay, w):
    """Density-conserving projection onto x_k <= x_{k-1} * decay_k.

    decay = 1 gives the monotone constraint of the conditioned reference ion
    (Part 1 Eqs. 59-64); decay = exp(-h_lower dr) gives Eqs. 80-84.
    """
    target = w @ base
    a, slope = _solve_coefficient(*jax.lax.stop_gradient((base, decay, w, target)))
    a, slope = jax.lax.stop_gradient((a, slope))
    # One Newton step written in the differentiable inputs: value unchanged at
    # the root, derivative given by the implicit function theorem.
    a = a + (target - w @ _capped(base, a, decay)) / slope
    return _capped(base, a, decay)


def floor_decay(base, decay, w):
    """x_k >= x_{k-1} * decay_k followed by renormalisation (Eqs. 91-92)."""
    def step(previous, item):
        value, factor = item
        current = jnp.maximum(value, previous * factor)
        return current, current

    _, tail = jax.lax.scan(step, base[0], (base[1:], decay[1:]))
    raised = jnp.concatenate([base[:1], tail])
    return raised * (w @ base) / (w @ raised)


def cap_deficit(base, decay, w):
    """Electrons removed by the upper decay limit before the density is refilled."""
    return w @ (base - _clip_decay(base, decay))
