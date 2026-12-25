import numpy as np
import pytest

from densityforge.esp import (accumulate, constrained_least_squares, feature_matrix,
                              pack_multipoles, quadratic)
from densityforge.multipoles import spherical_potential

pyscf = pytest.importorskip("pyscf")
from densityforge.pyscf_esp import exact_electron_potential, qm_statistics, surface_points

WATER = [["O", (0.0, 0.0, 0.117)], ["H", (0.0, 0.757, -0.47)], ["H", (0.02, -0.76, -0.46)]]


def test_sufficient_statistics_match_direct_error():
    centers = np.array([[0.0, 0.0, 0.0], [1.2, -0.3, 0.4]])
    points = np.random.default_rng(2).normal(size=(37, 3))
    V = np.random.default_rng(3).normal(size=37)
    w = np.random.default_rng(4).uniform(0.2, 2.0, size=37)
    A = feature_matrix(points, centers)
    stats = accumulate(points, V, centers, w)
    x = np.random.default_rng(5).normal(size=18)
    direct = np.dot(w, (A @ x - V)**2)
    np.testing.assert_allclose(quadratic(stats, x), direct, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(stats.G, A.T @ (w[:, None]*A), atol=1e-12)


def test_custom_charge_features_match_direct_error():
    centers = np.array([[0.0, 0.0, 0.0], [1.2, -0.3, 0.4]])
    points = np.random.default_rng(6).normal(size=(29, 3))
    V = np.random.default_rng(7).normal(size=29)
    w = np.random.default_rng(8).uniform(0.2, 2.0, size=29)
    charge_features = np.random.default_rng(9).normal(size=(29, 2))
    A = feature_matrix(points, centers, charge_features=charge_features)
    stats = accumulate(points, V, centers, w, charge_features=charge_features)
    x = np.random.default_rng(10).normal(size=18)
    np.testing.assert_allclose(quadratic(stats, x), np.dot(w, (A @ x - V)**2),
                               rtol=1e-12, atol=1e-12)


def test_pack_multipoles_is_atom_major():
    x = pack_multipoles([1.0, 2.0], [[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                        np.arange(10.0).reshape(2, 5))
    np.testing.assert_array_equal(x, [1, 3, 4, 5, 0, 1, 2, 3, 4,
                                      2, 6, 7, 8, 5, 6, 7, 8, 9])


def test_constrained_least_squares_respects_total_charge():
    centers = np.array([[0.0, 0.0, 0.0], [1.2, -0.3, 0.4], [-0.7, 1.1, 0.3]])
    points = np.random.default_rng(11).normal(size=(41, 3))
    V = np.random.default_rng(12).normal(size=41)
    w = np.random.default_rng(13).uniform(0.2, 2.0, size=41)
    A = feature_matrix(points, centers)[:, ::9]
    stats = accumulate(points, V, centers, w)
    qstats = type(stats)(A.T @ (w[:, None]*A), A.T @ (w*V), stats.s,
                         stats.weight, stats.potential_rms)
    x = constrained_least_squares(qstats, -1.0, charge_indices=np.arange(3))
    np.testing.assert_allclose(x.sum(), -1.0, atol=1e-12)
    arbitrary = np.array([-1.0, 0.0, 0.0])
    assert quadratic(qstats, x) <= quadratic(qstats, arbitrary)


def test_quadrupole_features_match_far_field_expansion():
    center = np.array([[0.0, 0.0, 0.0]])
    q, mu = 0.7, np.array([0.1, -0.2, 0.3])
    quad = np.array([0.04, -0.03, 0.02, 0.05, -0.06])
    x = np.concatenate(([q], mu, quad))
    points = np.array([[4.0, 1.0, -0.5], [-2.0, 3.0, 1.0]])
    got = feature_matrix(points, center) @ x
    r = np.linalg.norm(points, axis=1)
    u = points / r[:, None]
    ux, uy, uz = u.T
    expected = q/r + mu @ u.T / r**2 + (
        3*quad[0]*ux*uy + 3*quad[1]*ux*uz + 3*quad[2]*uy*uz
        + 3*quad[3]*(ux*ux-uy*uy)/4 + quad[4]*(3*uz*uz-1)/4) / r**3
    np.testing.assert_allclose(got, expected, atol=1e-15)


def test_density_fit_matches_exact_potential():
    mol = pyscf.M(atom=WATER, basis="6-31g*", verbose=0)
    mf = mol.RHF()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    points, weights, _ = surface_points(mol.atom_coords(), ["O", "H", "H"], scales=(1.6,))
    result = qm_statistics(mf, points, weights)
    assert result["fit_rms_error"] < 5e-4
    # Removing near-nuclear points lowers the potential RMS; the absolute fit
    # error remains well below the multipole-model errors in the ladder.
    assert result["fit_rms_error"] / result["potential_rms"] < 1e-2
    assert np.isfinite(result["stats"].G).all()


def test_surface_points_exclude_neighbouring_nuclei():
    centers = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    points, weights, owner = surface_points(centers, ["C", "C"], scales=(1.4,))
    distances = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=-1)
    atoms = np.arange(2)[None, :]
    radii = np.array([1.70, 1.70]) * 1.8897259886
    assert np.all((owner[:, None] == atoms) | (distances >= radii[None, :]))
    assert len(points) < 2 * 302
    assert np.all(weights > 0)


def test_spherical_potential_matches_gaussian():
    import jax.numpy as jnp
    from scipy.special import erf
    from densityforge.ddec6 import Result
    from densityforge.quadrature import make_grid

    grid = make_grid(400, 26)
    n, alpha, Z = 8.0, 1.5, 8
    radial = n * (alpha / np.pi)**1.5 * np.exp(-alpha * grid.r**2)
    result = Result(jnp.zeros(1), jnp.zeros(1), jnp.zeros(1), jnp.zeros(1),
                    jnp.zeros((1, len(grid.r))), jnp.asarray(radial)[None, :], jnp.ones(1))
    radii = np.array([[0.2, 1.0, 3.0]])
    got = spherical_potential(result, jnp.array([Z]), jnp.asarray(radii), grid)
    u = np.sqrt(alpha) * radii
    inner = n * (erf(u) - 2 * u / np.sqrt(np.pi) * np.exp(-u*u))
    expected = ((Z - inner) / radii
                - 2 * n * np.sqrt(alpha / np.pi) * np.exp(-alpha * radii**2))
    np.testing.assert_allclose(got, expected, rtol=5e-4, atol=5e-5)
