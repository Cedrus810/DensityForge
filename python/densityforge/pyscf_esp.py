"""Density-fitted ESP on Merz--Kollman spheres (PySCF/NumPy only).

The full design matrix is never retained: points are processed in blocks and
only the 9N by 9N sufficient statistics G, g, s are returned.  Surface points,
potentials and weights are also available for the separate spherical
charge-penetration statistics computed by the engine.
"""
import numpy as np
import scipy.linalg
from pyscf import gto
from pyscf.df.incore import aux_e2

from .esp import accumulate
from .quadrature import _ORDERS

BONDI_RADII = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
               "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98}
AU_PER_ANGSTROM = 1.8897259886


def surface_points(centers, symbols, scales=(1.4, 1.6, 1.8, 2.0), n_ang=302):
    """MK spheres and area weights (bohr^2), ordered by atom and scale.

    Points lying inside another atom's Bondi sphere are discarded.  Otherwise
    overlapping molecular surfaces sample the near-singular potential at a
    neighbouring nucleus and dominate the unnormalised ESP fit.
    """
    from scipy.integrate import lebedev_rule
    for order in _ORDERS:
        omega, w_ang = lebedev_rule(order)
        if omega.shape[1] == n_ang:
            break
    else:
        raise ValueError(f"no Lebedev rule with {n_ang} points")
    omega, w_ang = omega.T, w_ang / w_ang.sum()
    points, weights, owner = [], [], []
    for a, (center, symbol) in enumerate(zip(centers, symbols)):
        try:
            radius = BONDI_RADII[symbol]
        except KeyError as exc:
            raise ValueError(f"no Bondi radius for {symbol}") from exc
        for scale in scales:
            r = scale * radius * AU_PER_ANGSTROM
            points.append(center + r * omega)
            weights.append(4 * np.pi * r*r * w_ang)
            owner.append(np.full(n_ang, a))
    points = np.concatenate(points)
    weights = np.concatenate(weights)
    owner = np.concatenate(owner)
    radii = np.array([BONDI_RADII[s] * AU_PER_ANGSTROM for s in symbols])
    distances = np.linalg.norm(points[:, None, :] - np.asarray(centers)[None, :, :], axis=-1)
    atoms = np.arange(len(symbols))[None, :]
    keep = np.all((owner[:, None] == atoms) | (distances >= radii[None, :]), axis=1)
    return points[keep], weights[keep], owner[keep]


def nuclear_potential(points, centers, charges):
    d = np.asarray(points)[:, None, :] - np.asarray(centers)[None, :, :]
    return np.sum(np.asarray(charges)[None, :] / np.linalg.norm(d, axis=-1), axis=1)


def density_fit(mol, dm, points, aux_basis="def2-universal-jkfit"):
    """Return the auxiliary molecule, coefficients and fitted electron potential."""
    dm = np.asarray(dm)
    dm = dm if dm.ndim == 2 else dm.sum(axis=0)
    aux = gto.M(atom=mol._atom, basis=aux_basis, spin=mol.spin, charge=mol.charge,
                unit="Bohr", verbose=0)
    metric = aux.intor("int2c2e")
    rhs = np.einsum("ij,ijP->P", dm, aux_e2(mol, aux, aosym="s1"))
    c = scipy.linalg.solve(metric, rhs, assume_a="pos")
    points = np.asarray(points)
    block = max(1, min(len(points), (32 * 1024**2) // (8 * aux.nao)))
    potential = np.empty(len(points))
    for start in range(0, len(points), block):
        fake = gto.fakemol_for_charges(points[start:start+block])
        aux_integrals = gto.intor_cross("int2c2e", aux, fake)
        potential[start:start+block] = c @ aux_integrals
    return aux, c, potential


def exact_electron_potential(mol, dm, points, block=2048):
    """Exact AO contraction with electron--point Coulomb integrals."""
    dm = np.asarray(dm)
    dm = dm if dm.ndim == 2 else dm.sum(axis=0)
    block = max(1, min(block, (64 * 1024**2) // (8 * mol.nao**2)))
    out = np.empty(len(points))
    for start in range(0, len(points), block):
        integrals = mol.intor("int1e_grids", grids=np.asarray(points[start:start+block]))
        out[start:start+block] = np.einsum("pq,gpq->g", dm, integrals)
    return out


def qm_statistics(mf, points, weights=None, aux_basis="def2-universal-jkfit",
                  exact_block=2048, exact=True):
    """Density-fitted potential and sufficient statistics for one molecule."""
    mol, dm = mf.mol, mf.make_rdm1()
    centers = mol.atom_coords()
    nuclear = nuclear_potential(points, centers, mol.atom_charges())
    _, _, fitted_electron = density_fit(mol, dm, points, aux_basis)
    fitted = nuclear - fitted_electron
    stats = accumulate(points, fitted, centers, weights)
    if exact:
        exact_potential = nuclear - exact_electron_potential(mol, dm, points, exact_block)
        delta = fitted - exact_potential
    else:
        exact_potential = delta = None
    return {"stats": stats, "potential": fitted, "exact": exact,
            "fit_max_error": float(np.max(np.abs(delta))) if exact else None,
            "fit_rms_error": float(np.sqrt(np.mean(delta*delta))) if exact else None,
            "potential_rms": float(np.sqrt(np.mean((exact_potential if exact_potential is not None else fitted)**2)))}
