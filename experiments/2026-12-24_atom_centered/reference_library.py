"""Generate and validate an independent spherical atomic reference library.

generate: reference_library.py generate OUTDIR   (PySCF environment)
compare:  reference_library.py compare WORKDIR   (JAX environment)

The generated profiles use B3LYP/aug-cc-pVTZ and explicit spherical averaging on
the same 500 pm / 100-shell grid as the compatibility loader.  The loader applies
the compatibility monotone envelope and electron-count normalization.
Only bound anions (q = -1) are generated; more negative ions are intentionally
absent rather than represented by unconstrained diffuse SCF solutions.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from densityforge.quadrature import BOHR_PER_PM

CHARGEMOL_REF = Path("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities")
GENERATED_REF = ROOT / "reference" / "generated_atomic_densities"
ELEMENTS = {"H": (1, 1), "C": (6, 4), "N": (7, 4), "O": (8, 3),
            "F": (9, 2), "S": (16, 4), "Cl": (17, 3)}
CUTOFF_PM = 500
NSHELLS = 100


def spherical_density(mol, mf, radii, order=27):
    from pyscf.dft import numint
    from scipy.integrate import lebedev_rule
    omega, w = lebedev_rule(order)
    omega = omega.T if omega.shape[0] == 3 else omega
    w = w / w.sum()
    n_ang = len(w)
    points = (radii[:, None, None] * omega[None, :, :]).reshape(-1, 3)
    ao = numint.eval_ao(mol, points)
    dm = mf.make_rdm1()
    dm = dm if dm.ndim == 2 else dm.sum(axis=0)
    rho = np.einsum("gi,gi->g", ao @ dm, ao).reshape(len(radii), n_ang)
    return rho @ w


def generate(outdir):
    import pyscf
    outdir.mkdir(parents=True, exist_ok=True)
    rcut = CUTOFF_PM * BOHR_PER_PM
    dr = rcut / NSHELLS
    radii = (np.arange(NSHELLS) + 0.5) * dr
    edges = np.arange(NSHELLS + 1) * dr
    volume = 4 * np.pi / 3 * np.diff(edges**3)
    metadata = {"basis": "aug-cc-pVTZ", "functional": "B3LYP",
                "cutoff_pm": CUTOFF_PM, "nshells": NSHELLS,
                "angular_points": 266, "lebedev_order": 27,
                "anion_policy": "q=-1 only; diffuse SCF", "ions": []}
    for symbol, (Z, qmax) in ELEMENTS.items():
        for q in range(-1, qmax + 1):
            electrons = Z - q
            path = outdir / f"c2_{Z:03d}_{Z:03d}_{electrons:03d}_{CUTOFF_PM:03d}_{NSHELLS:03d}.txt"
            cached = False
            if path.exists():
                values = path.read_text().lower().split("density in atomic units:")[1].split()
                rho = np.array(values[:NSHELLS], dtype=float)
                if rho.shape != (NSHELLS,) or not np.all(np.isfinite(rho)):
                    raise ValueError(f"invalid cached profile: {path}")
                energy, captured = None, float(volume @ rho)
                residual = (electrons - captured) / electrons if electrons else 0.0
                if abs(residual) < 0.2:
                    cached = True
            if not cached:
                if electrons == 0:
                    rho = np.zeros(NSHELLS)
                    energy = 0.0
                else:
                    mol = pyscf.M(atom=[(symbol, (0.0, 0.0, 0.0))], basis="aug-cc-pVTZ",
                                  charge=q, spin=electrons % 2, verbose=0)
                    mf = mol.RKS(xc="b3lyp")
                    mf.conv_tol = 1e-10
                    mf.max_cycle = 200
                    mf.level_shift = 0.2
                    mf.kernel()
                    if not mf.converged:
                        mf = mf.newton()
                        mf.conv_tol = 1e-10
                        mf.max_cycle = 100
                        mf.kernel()
                    if not mf.converged:
                        raise RuntimeError(f"{symbol} q={q}: SCF not converged")
                    rho = spherical_density(mol, mf, radii)
                    energy = float(mf.e_tot)
                captured = float(volume @ rho)
                header = (f"atomic number = {Z}\neffective nuclear charge = {Z}\n"
                          f"electron count = {electrons}\nnet charge = {q}\n"
                          "basis set = aug-cc-pVTZ\nexchange correlation functional = B3LYP\n"
                          f"cutoff radius (picometer) = {CUTOFF_PM}\nnumber of shells = {NSHELLS}\n"
                          "prepared by = DensityForge independent reference generator\n"
                          "prepared date = 2026-12-25\n"
                          f"magnetization = {electrons % 2}\ndensity in atomic units:\n")
                path.write_text(header + "\n".join(f"{v:.16e}" for v in rho) + "\n")
            record = {"symbol": symbol, "Z": Z, "q": q, "electrons": electrons,
                      "energy": energy, "captured_electrons": captured,
                      "tail_fraction": (electrons - captured) / electrons if electrons else 0.0,
                      "file": path.name, "cached": energy is None}
            metadata["ions"].append(record)
            print(symbol, q, f"tail={record['tail_fraction']:.3e}", flush=True)
    (outdir / "metadata.json").write_text(json.dumps(metadata, indent=1))


def compare(work):
    from densityforge import load_reference, make_grid
    from densityforge.esp import ESPStats, pack_multipoles, rrmse
    from densityforge.response import charges

    geometries = json.loads((HERE / "geometries.json").read_text())
    grid = make_grid(100, 302)
    records = {}
    for name in sorted(geometries):
        data = dict(np.load(work / f"{name}.npz"))
        esp = dict(np.load(work / f"esp_{name}.npz", allow_pickle=True))
        stats = ESPStats(esp["G"], esp["g"], float(esp["s"]),
                         float(esp["weight"]), float(esp["potential_rms"]))
        row = {}
        for label, directory in (("chargemol", CHARGEMOL_REF),
                                 ("generated", GENERATED_REF)):
            table = load_reference(directory, data["Z"], grid)
            result, schedule = charges(data, grid, table)
            q = np.asarray(result.charges)
            x = pack_multipoles(q, np.zeros((len(q), 3)), np.zeros((len(q), 5)))
            row[label] = {"charges": q.tolist(), "esp_rrmse": float(rrmse(stats, x))}
        delta = np.abs(np.array(row["generated"]["charges"]) - row["chargemol"]["charges"])
        row["charge_mae"] = float(delta.mean())
        row["charge_max"] = float(delta.max())
        records[name] = row
        print(name, "charge MAE/max", row["charge_mae"], row["charge_max"],
              "ESP", row["chargemol"]["esp_rrmse"], row["generated"]["esp_rrmse"], flush=True)
    target = HERE / "results" / "reference_library_comparison.json"
    target.write_text(json.dumps(records, indent=1))
    lines = ["# B5 自有参考库对照", "",
             "自有库：B3LYP/aug-cc-pVTZ，266 点 Lebedev-27 球平均，500 pm / 100 壳；仅含 q=-1 阴离子。", "",
             "| 分子 | 电荷 MAE / e | 电荷最大差 / e | Chargemol 库 L0 RRMSE | 自有库 L0 RRMSE |",
             "|---|---:|---:|---:|---:|"]
    for name, row in records.items():
        lines.append(f"| {name} | {row['charge_mae']:.5f} | {row['charge_max']:.5f} | "
                     f"{row['chargemol']['esp_rrmse']:.3%} | {row['generated']['esp_rrmse']:.3%} |")
    (HERE / "results" / "reference_library_comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"generate": generate, "compare": compare}[sys.argv[1]](Path(sys.argv[2]))
