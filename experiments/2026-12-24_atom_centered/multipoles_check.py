"""B1 validation: total dipole, CPSCF polarizability, grid convergence, Chargemol.

qm:     multipoles_check.py qm WORKDIR        (PySCF environment)
engine: multipoles_check.py engine WORKDIR    (JAX environment)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from densityforge.quadrature import make_grid

REF = Path("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities")
MOLECULES = {
    "water": [["O", (0.0, 0.0, 0.117)], ["H", (0.0, 0.757, -0.47)], ["H", (0.02, -0.76, -0.46)]],
    "formamide": [["O", (1.19, 0.24, 0.0)], ["C", (0.0, 0.42, 0.02)], ["N", (-0.94, -0.56, 0.0)],
                  ["H", (-0.45, 1.43, -0.03)], ["H", (-0.65, -1.52, 0.06)], ["H", (-1.92, -0.34, -0.02)]]}


def qm(work):
    import pyscf
    from densityforge import pyscf_adapter as adapter

    work.mkdir(parents=True, exist_ok=True)
    for name, atoms in MOLECULES.items():
        mol = pyscf.M(atom=atoms, basis="6-31g*", verbose=0)
        mf = mol.RHF()
        mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-9
        mf.kernel()
        assert mf.converged
        data = adapter.sample(mf, make_grid(400, 590))
        data["qm_dipole"] = mf.dip_moment(mol, dm=mf.make_rdm1(), unit="AU")
        response = adapter.field_response_dm(mf)
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            dipole_integrals = mol.intor_symmetric("int1e_r", comp=3)
        data["qm_polarizability"] = -np.einsum("xpq,yqp->xy", response, dipole_integrals)
        np.savez(work / f"multipoles_high_{name}.npz", **data)
        print(name, "dipole", data["qm_dipole"], "polarizability", data["qm_polarizability"], flush=True)


def parse_chargemol(path):
    lines = path.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if "Qxy, Qxz" in line]
    start = starts[-1] + 1
    rows = []
    for line in lines[start:]:
        fields = line.split()
        if len(fields) != 18:
            break
        rows.append([float(x) for x in fields])
    return np.asarray(rows)


def engine(work):
    import jax
    import jax.numpy as jnp
    from densityforge import load_reference
    from densityforge.ddec6 import noble_gas_core
    from densityforge.multipoles import multipoles
    from densityforge.response import charges

    grid = make_grid(100, 302)
    output = {}
    for name in MOLECULES:
        data = dict(np.load(work / f"resp_{name}.npz"))
        table = load_reference(REF, data["Z"], grid)
        result, schedule = charges(data, grid, table, chargemol_compat=True)
        out = multipoles(data, grid, table, schedule=schedule, result=result,
                         chargemol_compat=True)
        R, rho = jnp.asarray(data["R"]), jnp.asarray(data["rho"])
        Z = np.asarray(data["Z"])
        core = noble_gas_core(Z)

        @jax.jit
        def total_dipole(rho):
            o = multipoles({**data, "Z": Z, "rho": rho}, grid, table, schedule=schedule,
                           core=core,
                           chargemol_compat=True)
            return jnp.sum(o.charges[:, None] * R + o.dipoles, axis=0)

        deriv = np.stack([np.asarray(jax.jvp(total_dipole, (rho,), (t,))[1])
                          for t in jnp.asarray(data["rho_field"])], axis=1)
        total = np.asarray(jnp.sum(out.charges[:, None] * R + out.dipoles, axis=0))
        output[name] = {"dipole": total.tolist(), "polarizability": deriv.tolist()}
        print(name, "dipole", total, "sum dq/dF", np.abs(deriv).sum(), flush=True)

        high_path = work / f"multipoles_high_{name}.npz"
        if high_path.exists():
            high = dict(np.load(high_path))
            fine_grid = make_grid(400, 590)
            fine_table = load_reference(REF, high["Z"], fine_grid)
            fine = multipoles(high, fine_grid, fine_table, chargemol_compat=True)
            fine_total = np.asarray(jnp.sum(fine.charges[:, None] * jnp.asarray(high["R"])
                                            + fine.dipoles, axis=0))
            delta = fine_total - total
            output[name]["grid_delta_dipole"] = delta.tolist()
            output[name]["qm_dipole"] = high["qm_dipole"].tolist()
            output[name]["qm_polarizability"] = high["qm_polarizability"].tolist()
            output[name]["charge_grid_delta"] = (np.asarray(fine.charges) - np.asarray(out.charges)).tolist()
            print(name, "grid dipole delta", delta, "QM residual", total-high["qm_dipole"],
                  "polarization max error", np.abs(deriv-high["qm_polarizability"]).max(), flush=True)

    names = sorted(p.stem for p in (HERE / "results").glob("*.json")
                   if p.stem not in ("continuity", "multipoles", "esp_model_ladder"))
    errors = []
    comparison = {}
    for name in names:
        data = dict(np.load(work / f"{name}.npz"))
        table = load_reference(REF, data["Z"], grid)
        result, schedule = charges(data, grid, table, chargemol_compat=True)
        out = multipoles(data, grid, table, schedule=schedule, result=result, chargemol_compat=True)
        rows = parse_chargemol(HERE / "chargemol_runs" / name / f"{name}.output")
        ref = rows[:, [6, 7, 8, 10, 11, 12, 13, 14]]
        got = np.concatenate([np.asarray(out.dipoles), np.asarray(out.quadrupoles)], axis=1)
        error = np.abs(got-ref)
        errors.append(error)
        comparison[name] = {"mae": float(error.mean()), "max": float(error.max()),
                            "max_abs_difference": float(error.max())}
        print(name, "multipole MAE", error.mean(), "max", error.max(), flush=True)
    output["chargemol_multipole_max_error"] = float(np.concatenate(errors).max())
    output["chargemol_comparison"] = comparison
    (HERE / "results" / "multipoles.json").write_text(json.dumps(output, indent=1))


if __name__ == "__main__":
    {"qm": qm, "engine": engine}[sys.argv[1]](Path(sys.argv[2]))
