"""Charge responses (density response from CPSCF, then jvp) against finite differences of SCF + DDEC6.

usage: response_check.py qm WORKDIR [STEP]      (PySCF environment)
       response_check.py engine WORKDIR [STEP]  (JAX environment)
RHF/6-31G*, so that no XC-grid response enters the finite differences.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from densityforge.quadrature import make_grid

MOLECULES = {
    "water": [["O", (0.0, 0.0, 0.117)], ["H", (0.0, 0.757, -0.47)], ["H", (0.02, -0.76, -0.46)]],
    "formamide": [["O", (1.19, 0.24, 0.0)], ["C", (0.0, 0.42, 0.02)], ["N", (-0.94, -0.56, 0.0)],
                  ["H", (-0.45, 1.43, -0.03)], ["H", (-0.65, -1.52, 0.06)], ["H", (-1.92, -0.34, -0.02)]]}
FIELD = np.array([0.3, 0.5, -0.8])
H_FIELD = H_MOVE = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
grid, work = make_grid(100, 302), Path(sys.argv[2])


def move(n):
    return np.random.default_rng(1).normal(size=(n, 3))


def qm():
    import pyscf
    from densityforge import pyscf_adapter as adapter

    def scf(atoms, field=None, unit="Angstrom"):
        mol = pyscf.M(atom=atoms, basis="6-31g*", unit=unit, verbose=0)
        mf = mol.RHF()
        if field is not None:
            core = mf.get_hcore() + np.einsum("x,xpq->pq", field, mol.intor_symmetric("int1e_r", comp=3))
            mf.get_hcore = lambda *_: core
        mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-8
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("SCF not converged")
        return mf

    for name, atoms in MOLECULES.items():
        base = adapter.sample(scf(atoms), grid, field=True, nuclear=True)
        np.savez(work / f"resp_{name}.npz", **base)
        for sign, tag in ((1, "p"), (-1, "m")):
            np.savez(work / f"resp_{name}_field_{tag}.npz",
                     **adapter.sample(scf(atoms, sign * H_FIELD * FIELD), grid))
            moved = [[int(z), tuple(r)] for z, r in
                     zip(base["Z"], base["R"] + sign * H_MOVE * move(len(atoms)))]
            np.savez(work / f"resp_{name}_move_{tag}.npz", **adapter.sample(scf(moved, unit="Bohr"), grid))
        print(name, "sampled", flush=True)


def engine():
    from densityforge import load_reference
    from densityforge.response import charges, field_derivative, nuclear_derivative
    ref = "/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities"
    for name in MOLECULES:
        data = dict(np.load(work / f"resp_{name}.npz"))
        table = load_reference(ref, data["Z"], grid)
        q = lambda tag: np.asarray(charges(np.load(work / f"resp_{name}_{tag}.npz"), grid, table)[0].charges)
        result, dq_df = field_derivative(data, grid, table)
        _, dq_dr = nuclear_derivative(data, grid, table)
        for label, analytic, h in (
                ("dq/dF", dq_df @ FIELD, H_FIELD),
                ("dq/dR", np.einsum("abx,bx->a", dq_dr, move(len(data["Z"]))), H_MOVE)):
            tag = "field" if label == "dq/dF" else "move"
            fd = (q(tag + "_p") - q(tag + "_m")) / (2 * h)
            print(f"{name:10s} {label} max|value| {np.abs(fd).max():.4f}  max error {np.abs(analytic - fd).max():.1e}"
                  f"  relative {np.abs(analytic - fd).max() / np.abs(fd).max():.1e}", flush=True)
        print(f"{name:10s} charge conservation |sum dq/dF| {np.abs(dq_df.sum(0)).max():.1e}"
              f"  |sum dq/dR| {np.abs(dq_dr.sum(0)).max():.1e}"
              f"  translation |sum_B dq/dR_B| {np.abs(dq_dr.sum(1)).max():.1e}", flush=True)


{"qm": qm, "engine": engine}[sys.argv[1]]()
