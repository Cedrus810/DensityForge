import jax
import jax.numpy as jnp
import numpy as np
from densityforge.quadrature import make_grid
from densityforge.radial import cap_decay, floor_decay, interp_log

GRID = make_grid(100, 26)
R = GRID.r
W = GRID.w_rad
BUMP = jnp.exp(-1.3 * R) * (1 + 0.8 * jnp.exp(-((R - 3.0) / 0.5) ** 2))
DECAY = jnp.exp(-1.0 * jnp.diff(R, prepend=0.0))


def check_directional(f, x, direction, step=1e-6, tol=1e-4):
    _, jvp = jax.jvp(f, (x,), (direction,))
    fd = (f(x + step * direction) - f(x - step * direction)) / (2 * step)
    scale = jnp.max(jnp.abs(fd))
    assert jnp.max(jnp.abs(jvp - fd)) < tol * scale
    probe = jnp.cos(jnp.arange(jvp.size)).reshape(jvp.shape)
    vjp = jax.vjp(f, x)[1](probe)[0]
    np.testing.assert_allclose(jnp.sum(vjp * direction), jnp.sum(jvp * probe), rtol=1e-9)


def test_radial_quadrature_gaussian_and_slater():
    for a in (0.3, 5.0, 100.0):
        np.testing.assert_allclose(W @ jnp.exp(-a * R**2), (np.pi / a) ** 1.5, rtol=1e-7)
    np.testing.assert_allclose(W @ jnp.exp(-16.0 * R), 8 * np.pi / 16.0**3, rtol=1e-6)


def test_interpolation_reproduces_exponential_and_is_continuous():
    log_w = -2.0 * R + 0.3
    d = jnp.linspace(0.01, 9.0, 400)
    np.testing.assert_allclose(interp_log(log_w, d, GRID.rcut), -2.0 * d + 0.3, atol=1e-10)
    values = jnp.log(BUMP)
    edge = R[3:-3]
    jump = interp_log(values, edge + 1e-9, GRID.rcut) - interp_log(values, edge - 1e-9, GRID.rcut)
    assert jnp.max(jnp.abs(jump)) < 1e-7


def test_cap_decay_conserves_and_bounds():
    for decay in (jnp.ones_like(R), DECAY):
        x = cap_decay(BUMP, decay, W)
        np.testing.assert_allclose(W @ x, W @ BUMP, rtol=1e-12)
        assert jnp.all(x[1:] <= x[:-1] * decay[1:] * (1 + 1e-12))
        assert jnp.all(x >= 0)


def test_cap_decay_is_identity_when_inactive():
    x = jnp.exp(-1.3 * R)
    np.testing.assert_allclose(cap_decay(x, jnp.ones_like(R), W), x, rtol=1e-12)


def test_floor_decay_conserves_and_bounds():
    steep = jnp.exp(-4.0 * R)
    limit = jnp.exp(-2.5 * jnp.diff(R, prepend=0.0))
    x = floor_decay(steep, limit, W)
    np.testing.assert_allclose(W @ x, W @ steep, rtol=1e-12)
    assert jnp.all(x[1:] >= x[:-1] * limit[1:] * (1 - 1e-12))


def test_constraint_derivatives():
    direction = BUMP * jnp.sin(1.7 * jnp.arange(R.size))
    check_directional(lambda x: cap_decay(x, jnp.ones_like(R), W), BUMP, direction)
    check_directional(lambda x: cap_decay(x, DECAY, W), BUMP, direction)
    check_directional(lambda d: cap_decay(BUMP, d, W), DECAY, -DECAY * R / 10)
    steep = jnp.exp(-4.0 * R)
    limit = jnp.exp(-2.5 * jnp.diff(R, prepend=0.0))
    check_directional(lambda x: floor_decay(x, limit, W), steep, steep * jnp.cos(R))
    check_directional(lambda d: floor_decay(steep, d, W), limit, -limit * R / 10)


def test_zero_density_has_finite_derivative():
    base = jnp.where(R > 6.0, 0.0, BUMP)
    grad = jax.grad(lambda x: jnp.sum(cap_decay(x, DECAY, W) * R))(base)
    assert jnp.all(jnp.isfinite(grad))
