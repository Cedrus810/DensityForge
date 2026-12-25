import jax
import jax.numpy as jnp
import numpy as np
import pytest
from densityforge import atom_points, find_schedule, load_reference, make_grid, partition


def gaussians(points, R, populations, alpha):
    rho = 0.0
    for center, n, a in zip(R, populations, alpha):
        d2 = jnp.sum((points - center) ** 2, axis=-1)
        rho = rho + n * (a / jnp.pi) ** 1.5 * jnp.exp(-a * d2)
    return rho


GRID = make_grid(60, 110)


def run(ref, Z, R, populations, alpha, **kw):
    R = jnp.asarray(R, float)
    rho = gaussians(atom_points(R, GRID), R, populations, alpha)
    table = load_reference(ref, Z, GRID)
    return find_schedule(np.array(Z), R, rho, GRID, table, float(sum(populations)), **kw), (R, rho, table)


@pytest.mark.parametrize("Z,n", [(8, 8.0), (8, 9.0), (8, 10.0), (17, 18.0), (6, 5.4), (1, 0.6)])
def test_single_atom_gets_the_total_charge(reference_dir, Z, n):
    (result, schedule), _ = run(reference_dir, [Z], [[0.1, 0.2, 0.3]], [n], [1.5])
    np.testing.assert_allclose(result.charges, [Z - n], atol=1e-10)
    assert schedule == (False,) * 4


def test_equivalent_atoms_and_charge_sum(reference_dir):
    R = [[0, 0, 0.22], [0, 1.43, -0.89], [0, -1.43, -0.89]]
    (result, _), _ = run(reference_dir, [8, 1, 1], R, [8.6, 0.7, 0.7], [1.8, 0.8, 0.8])
    assert abs(result.charges[1] - result.charges[2]) < 1e-10
    np.testing.assert_allclose(jnp.sum(result.charges), 0.0, atol=1e-10)
    assert result.charges[0] < -0.2 < 0.1 < result.charges[1]


def test_hydrogen_beyond_reference_range_is_finite(reference_dir):
    (result, _), _ = run(reference_dir, [9, 1], [[0, 0, 0], [0, 0, 1.73]], [9.98, 0.02], [1.5, 1.0])
    assert jnp.all(jnp.isfinite(result.charges))


def test_kappa_branch_keeps_valence_nonnegative(reference_dir):
    # The second atom holds fewer than its ten core electrons, so kappa has to act.
    Z, R = np.array([11, 11]), jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    rho = gaussians(atom_points(R, GRID), R, [10.0, 9.98], [4.0, 4.0])
    rho = rho + gaussians(atom_points(R, GRID), R[:1], [1.0], [1.2])
    table = load_reference(reference_dir, Z, GRID)
    result, schedule = find_schedule(Z, R, rho, GRID, table, 20.98)
    assert any(schedule)
    assert schedule.count(False) == 4 and not schedule[0] and not schedule[-1]
    assert jnp.all(1.0 - result.charges > -1e-5)
    replay = partition(Z, R, rho, GRID, table, 20.98, schedule=schedule)
    np.testing.assert_allclose(replay.charges, result.charges, atol=1e-12)


def test_density_coordinate_and_parameter_derivatives(reference_dir):
    Z = np.array([8, 1, 1])
    R0 = [[0, 0, 0.22], [0.1, 1.43, -0.89], [0, -1.5, -0.80]]
    pops, alpha = [8.6, 0.7, 0.7], [1.8, 0.8, 0.8]
    (_, schedule), (R, rho, table) = run(reference_dir, Z, R0, pops, alpha)
    from densityforge import DEFAULT

    @jax.jit
    def f(rho, R, params):
        return partition(Z, R, rho, GRID, table, 10.0, params, schedule).charges

    key = jax.random.PRNGKey(0)
    d_rho = rho * jnp.sin(3 * atom_points(R, GRID) @ jnp.array([1.0, 0.7, -0.4]))
    d_R = jax.random.normal(key, R.shape)
    d_p = type(DEFAULT)(0.3, 0.2, 0.1, -0.4, 0.5)

    def along(t, which):
        return f(rho + t * d_rho if which == 0 else rho,
                 R + t * d_R if which == 1 else R,
                 type(DEFAULT)(*(p + t * d for p, d in zip(DEFAULT, d_p))) if which == 2 else DEFAULT)

    for which, h in ((0, 1e-5), (1, 1e-5), (2, 1e-5)):
        _, jvp = jax.jvp(lambda t: along(t, which), (0.0,), (1.0,))
        fd = (along(h, which) - along(-h, which)) / (2 * h)
        assert jnp.max(jnp.abs(jvp - fd)) < 1e-4 * jnp.max(jnp.abs(fd)), (which, jvp, fd)
        assert abs(jnp.sum(jvp)) < 1e-9
    bar = jnp.array([0.3, -1.0, 0.7])
    grad = jax.grad(lambda x: f(x, R, DEFAULT) @ bar)(rho)
    _, jvp = jax.jvp(lambda t: along(t, 0), (0.0,), (1.0,))
    np.testing.assert_allclose(jnp.sum(grad * d_rho), jvp @ bar, rtol=1e-8)


def test_zero_density_points_give_finite_gradient(reference_dir):
    Z = np.array([8, 1])
    (_, schedule), (R, rho, table) = run(reference_dir, Z, [[0, 0, 0], [0, 0, 1.8]], [8.3, 0.7], [1.8, 0.8])
    rho = jnp.where(rho < 1e-8, 0.0, rho)
    grad = jax.jit(jax.grad(
        lambda x: partition(Z, R, x, GRID, table, 9.0, schedule=schedule).charges[0]))(rho)
    assert jnp.all(jnp.isfinite(grad))
