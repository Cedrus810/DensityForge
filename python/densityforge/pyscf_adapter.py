"""PySCF densities on the atom-centred grid and their CPSCF responses.

NumPy only: `sample` returns plain arrays that can be saved with np.savez and
partitioned by `densityforge.response` in another process or environment.
Closed-shell mean fields for the responses; any spin for the density itself.
"""
import numpy as np
import scipy.linalg
from pyscf.dft import numint
from pyscf.scf import cphf

from .quadrature import atom_points
from .wfx import Wavefunction

BLOCK = 8192


def total_dm(dm):
    dm = np.asarray(dm)
    return dm if dm.ndim == 2 else dm.sum(axis=0)


def density(mol, dm, points):
    """Electron density of a total density matrix at points of any leading shape."""
    dm = total_dm(dm)
    flat = np.asarray(points).reshape(-1, 3)
    out = np.empty(len(flat))
    for i in range(0, len(flat), BLOCK):
        ao = numint.eval_ao(mol, flat[i:i + BLOCK])
        out[i:i + BLOCK] = np.einsum("gi,gi->g", ao @ dm, ao)
    return out.reshape(np.shape(points)[:-1])


def _closed_shell(mf):
    if np.ndim(mf.mo_occ) != 1 or np.any((mf.mo_occ != 0) & (mf.mo_occ != 2)):
        raise NotImplementedError("CPSCF responses are implemented for closed shells only")
    occupied = mf.mo_occ > 0
    return mf.mo_coeff[:, occupied], mf.mo_coeff[:, ~occupied]


def field_response_dm(mf):
    """dD/dF for the perturbation h -> h + F.r (F is the electric field), shape (3, n, n)."""
    occ, vir = _closed_shell(mf)
    with mf.mol.with_common_orig((0.0, 0.0, 0.0)):
        dipole = mf.mol.intor_symmetric("int1e_r", comp=3)
    h1 = np.einsum("pa,xpq,qi->xai", vir, dipole, occ)
    response = mf.gen_response(hermi=1)

    def to_dm(x):
        half = np.einsum("pa,xai,qi->xpq", vir, x, occ) * 2
        return half + half.transpose(0, 2, 1)

    def induced(x):
        # The Krylov solver passes a varying number of trial vectors.
        potential = response(to_dm(x.reshape((-1,) + h1.shape[1:])))
        return np.einsum("pa,xpq,qi->xai", vir, potential, occ).reshape(x.shape)

    x = cphf.solve(induced, mf.mo_energy, mf.mo_occ, h1, tol=1e-11, max_cycle=60)[0]
    return to_dm(x.reshape(h1.shape))


def nuclear_response_dm(mf):
    """Orbital part of dD/dR in the moving AO basis, shape (N, 3, n, n)."""
    occ, _ = _closed_shell(mf)
    hessian = mf.Hessian()
    hessian.conv_tol_cpscf = 1e-11
    h1 = hessian.make_h1(mf.mo_coeff, mf.mo_occ)
    mo1, _ = hessian.solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1)
    out = []
    for atom in range(mf.mol.natm):
        half = 2 * np.einsum("xpi,qi->xpq", np.asarray(mo1[atom]), occ)
        out.append(half + half.transpose(0, 2, 1))
    return np.array(out)


def _basis_motion(mol, dm, points):
    """d rho / d R_A at sphere points that ride on their own atom, shape (N, 3, ...)."""
    shape = np.shape(points)
    flat = np.asarray(points).reshape(-1, 3)
    owner = np.repeat(np.arange(shape[0]), np.prod(shape[1:-1]))
    slices = mol.aoslice_by_atom()[:, 2:]
    out = np.zeros((mol.natm, 3, len(flat)))
    for i in range(0, len(flat), BLOCK):
        ao, *grad = numint.eval_ao(mol, flat[i:i + BLOCK], deriv=1)
        ao_dm = ao @ dm
        for x in range(3):
            pair = 2 * grad[x] * ao_dm
            for atom, (p0, p1) in enumerate(slices):
                out[atom, x, i:i + BLOCK] = -pair[:, p0:p1].sum(axis=1)
            gradient = pair.sum(axis=1)
            own = owner[i:i + BLOCK]
            out[own, x, np.arange(i, i + len(own))] += gradient
    return out.reshape((mol.natm, 3) + shape[:-1])


def sample(mf, grid, field=False, nuclear=False):
    """Density (and first-order densities) of a converged mean field at the sphere points.

    rho_field[x]      : d rho / d F_x at fixed points
    rho_nuclear[A, x] : d rho / d R_Ax at points that move with their own atom
    """
    mol, dm = mf.mol, total_dm(mf.make_rdm1())
    R = mol.atom_coords()
    points = atom_points(R, grid)
    data = {"Z": mol.atom_charges(), "R": R, "n_electrons": float(mol.nelectron),
            "rho": density(mol, dm, points)}
    if field:
        data["rho_field"] = np.stack([density(mol, d, points) for d in field_response_dm(mf)])
    if nuclear:
        orbital = np.stack([[density(mol, d, points) for d in per_atom]
                            for per_atom in nuclear_response_dm(mf)])
        data["rho_nuclear"] = orbital + _basis_motion(mol, dm, points)
    return data


def to_wavefunction(mf):
    """Occupied orbitals over Cartesian primitives, for WFX export."""
    mol = mf.mol
    if mol.has_ecp():
        raise ValueError("WFX export needs an all-electron basis")
    angular = {0: np.sqrt(1 / (4 * np.pi)), 1: np.sqrt(3 / (4 * np.pi))}
    if np.ndim(mf.mo_occ) == 1:
        sets = [(mf.mo_coeff, mf.mo_occ, None)]
    else:
        sets = [(mf.mo_coeff[0], mf.mo_occ[0], "Alpha"), (mf.mo_coeff[1], mf.mo_occ[1], "Beta")]
    to_cart = np.eye(mol.nao) if mol.cart else mol.cart2sph_coeff(normalized="sp")
    centre, power, exponent, blocks = [], [], [], []
    for shell in range(mol.nbas):
        l, exps = mol.bas_angular(shell), mol.bas_exp(shell)
        radial = mol._libcint_ctr_coeff(shell) * angular.get(l, 1.0)
        monomials = [(x, y, l - x - y) for x in range(l, -1, -1) for y in range(l - x, -1, -1)]
        # primitive (p, m) contributes radial[p, c] to Cartesian AO (c, m)
        blocks.append(np.einsum("pc,mn->pmcn", radial, np.eye(len(monomials))).reshape(
            len(exps) * len(monomials), -1))
        for a in exps:
            for m in monomials:
                centre.append(mol.bas_atom(shell))
                power.append(m)
                exponent.append(a)
    prim_to_ao = scipy.linalg.block_diag(*blocks) @ to_cart
    coefficient, occupation, spin = [], [], []
    for c, occ, label in sets:
        keep = occ > 0
        coefficient.append((prim_to_ao @ c[:, keep]).T)
        occupation.append(occ[keep])
        spin += [label or "Alpha and Beta"] * int(keep.sum())
    return Wavefunction(mol.atom_charges(), mol.atom_coords(), float(mol.charge),
                        np.array(centre), np.array(power), np.array(exponent),
                        np.vstack(coefficient), np.concatenate(occupation), spin)
