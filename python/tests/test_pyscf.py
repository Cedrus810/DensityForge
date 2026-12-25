import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from densityforge import pyscf_adapter as adapter
from densityforge.quadrature import atom_points, make_grid
from densityforge.wfx import density, read_wfx, write_wfx

GRID = make_grid(75, 194)
FORMAMIDE = [["O", (1.19, 0.24, 0.0)], ["C", (0.0, 0.42, 0.02)], ["N", (-0.94, -0.56, 0.0)],
             ["H", (-0.45, 1.43, -0.03)], ["H", (-0.65, -1.52, 0.06)], ["H", (-1.92, -0.34, -0.02)]]
WATER = [["O", (0.0, 0.0, 0.117)], ["H", (0.0, 0.757, -0.47)], ["H", (0.02, -0.76, -0.46)]]


def scf(atoms, field=None, basis="6-31g*", unit="Angstrom"):
    mol = pyscf.M(atom=atoms, basis=basis, unit=unit, verbose=0)
    mf = mol.RHF()
    if field is not None:
        with mol.with_common_orig((0, 0, 0)):
            r = mol.intor_symmetric("int1e_r", comp=3)
        core = mf.get_hcore() + np.einsum("x,xpq->pq", field, r)
        mf.get_hcore = lambda *_: core
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-9
    mf.kernel()
    assert mf.converged
    return mf


def test_wfx_roundtrip_matches_pyscf_density():
    mf = scf(FORMAMIDE, basis="def2-tzvp")
    wfn = read_wfx(write_wfx(adapter.to_wavefunction(mf)))
    points = np.asarray(atom_points(mf.mol.atom_coords(), make_grid(12, 26)))
    expected = adapter.density(mf.mol, mf.make_rdm1(), points)
    np.testing.assert_allclose(density(wfn, points), expected, atol=1e-10 * expected.max())


def test_field_density_matches_finite_field():
    data = adapter.sample(scf(WATER), GRID, field=True)
    direction, h = np.array([0.3, 0.5, -0.8]), 1e-3
    plus, minus = (adapter.sample(scf(WATER, s * h * direction), GRID)["rho"] for s in (1, -1))
    fd = (plus - minus) / (2 * h)
    analytic = np.einsum("x,x...->...", direction, data["rho_field"])
    assert np.abs(analytic - fd).max() < 1e-4 * np.abs(fd).max()


def test_nuclear_density_matches_displaced_scf():
    data = adapter.sample(scf(WATER), GRID, nuclear=True)
    step = np.random.default_rng(1).normal(size=data["R"].shape)
    h, rho = 1e-4, []
    for s in (1, -1):
        atoms = [[int(z), tuple(r)] for z, r in zip(data["Z"], data["R"] + s * h * step)]
        rho.append(adapter.sample(scf(atoms, unit="Bohr"), GRID)["rho"])
    fd = (rho[0] - rho[1]) / (2 * h)
    analytic = np.einsum("bx,bx...->...", step, data["rho_nuclear"])
    assert np.abs(analytic - fd).max() < 1e-4 * np.abs(fd).max()
