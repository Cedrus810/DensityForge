"""B4 conformer scan: QM densities/ESP followed by fixed-charge error analysis.

qm:     conformations.py qm WORKDIR       (PySCF environment)
engine: conformations.py engine WORKDIR   (JAX environment)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from densityforge.quadrature import make_grid

REF = Path("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities")


def rotate(points, indices, origin, axis, angle):
    points = np.array(points, dtype=float, copy=True)
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    rotation = np.eye(3) * c + s * k + (1 - c) * np.outer(axis, axis)
    indices = np.asarray(indices)
    points[indices] = (points[indices] - origin) @ rotation.T + origin
    return points


def conformers():
    # Atom order: C0 C1 O0 O1 H(C0a) H(C0b) H(C1a) H(C1b) H(O0) H(O1).
    eg = np.array([[-0.75, 0.0, 0.0], [0.75, 0.0, 0.0],
                   [-1.50, 1.25, 0.0], [1.50, 1.25, 0.0],
                   [-1.15, -0.55, 0.90], [-1.15, -0.55, -0.90],
                   [1.15, -0.55, 0.90], [1.15, -0.55, -0.90],
                   [-1.90, 2.05, 0.0], [1.90, 2.05, 0.0]])
    eg_right = [1, 3, 6, 7, 9]
    eg_cases = []
    for angle in (np.pi / 3, np.pi, 5 * np.pi / 3):
        coords = rotate(eg, eg_right, eg[0], eg[1] - eg[0], angle)
        symbols = ["C", "C", "O", "O", "H", "H", "H", "H", "H", "H"]
        eg_cases.append([[s, r] for s, r in zip(symbols, coords)])

    # Atom order: C(Me) C(=O) O N H(N) C(Me) and six methyl hydrogens.
    nma = np.array([[-1.50, 0.0, 0.0], [0.0, 0.0, 0.0], [0.30, 1.30, 0.0],
                    [1.40, -0.80, 0.0], [1.15, -1.80, 0.0], [2.65, -1.05, 0.0],
                    [-1.85, 0.50, 0.90], [-1.85, -0.55, 0.90], [-1.80, 0.00, -0.95],
                    [2.75, -2.05, 0.0], [3.55, -0.60, 0.85], [3.45, -0.65, -0.85]])
    nma_right = [3, 4, 5, 9, 10, 11]
    nma_cases = []
    for angle in (0.0, 2 * np.pi / 3, 4 * np.pi / 3):
        coords = rotate(nma, nma_right, nma[1], nma[3] - nma[1], angle)
        symbols = ["C", "C", "O", "N", "H", "C", "H", "H", "H", "H", "H", "H"]
        nma_cases.append([[s, r] for s, r in zip(symbols, coords)])
    return {"ethylene_glycol": eg_cases, "nma": nma_cases}


def qm(work):
    import pyscf
    from densityforge import pyscf_adapter as adapter
    from densityforge.pyscf_esp import qm_statistics, surface_points

    work.mkdir(parents=True, exist_ok=True)
    grid = make_grid(100, 302)
    for name, cases in conformers().items():
        for index, atoms in enumerate(cases):
            mol = pyscf.M(atom=atoms, basis="def2-svp", charge=0, verbose=0)
            mf = mol.RKS(xc="b3lyp")
            mf.conv_tol = 1e-10
            mf.kernel()
            if not mf.converged:
                raise RuntimeError(f"{name}[{index}]: SCF not converged")
            data = adapter.sample(mf, grid)
            symbols = [a[0] for a in atoms]
            points, weights, owner = surface_points(mol.atom_coords(), symbols)
            esp = qm_statistics(mf, points, weights, exact=False)
            stats = esp["stats"]
            np.savez(work / f"b4_{name}_{index}.npz", **data,
                     symbols=np.array(symbols), G=stats.G, g=stats.g, s=stats.s,
                     weight=stats.weight, potential_rms=stats.potential_rms,
                      points=points, weights=weights, potential=esp["potential"],
                     energy=mf.e_tot)
            print(name, index, f"E={mf.e_tot:.10f}", f"points={len(points)}", flush=True)


def engine(work):
    from densityforge import load_reference
    from densityforge.esp import (ESPStats, constrained_least_squares,
                                  pack_multipoles, rrmse)
    from densityforge.response import charges

    grid = make_grid(100, 302)
    records = {}
    for name in conformers():
        paths = sorted(work.glob(f"b4_{name}_*.npz"))
        if not paths:
            raise FileNotFoundError(f"no B4 data for {name}")
        entries = []
        for path in paths:
            data = dict(np.load(path))
            table = load_reference(REF, data["Z"], grid)
            result, schedule = charges(data, grid, table)
            stats = ESPStats(data["G"], data["g"], float(data["s"]),
                             float(data["weight"]), float(data["potential_rms"]))
            entries.append({"data": data, "charges": np.asarray(result.charges),
                            "stats": stats, "schedule": schedule})
        q = np.stack([e["charges"] for e in entries])
        mean_q = q.mean(axis=0)
        total = ESPStats(sum(e["stats"].G for e in entries),
                         sum(e["stats"].g for e in entries),
                         sum(e["stats"].s for e in entries),
                         sum(e["stats"].weight for e in entries),
                         np.sqrt(sum(e["stats"].s for e in entries) /
                                 sum(e["stats"].weight for e in entries)))
        qidx = np.arange(0, total.G.shape[0], 9)
        qstats = ESPStats(total.G[np.ix_(qidx, qidx)], total.g[qidx], total.s,
                          total.weight, total.potential_rms)
        common_q = constrained_least_squares(qstats, float(np.sum(entries[0]["data"]["Z"]) -
                                                             entries[0]["data"]["n_electrons"]),
                                             charge_indices=np.arange(len(qidx)))
        rows = []
        for index, entry in enumerate(entries):
            x = pack_multipoles(entry["charges"], np.zeros((len(mean_q), 3)),
                                np.zeros((len(mean_q), 5)))
            xm = pack_multipoles(mean_q, np.zeros((len(mean_q), 3)),
                                 np.zeros((len(mean_q), 5)))
            xc = pack_multipoles(common_q, np.zeros((len(mean_q), 3)),
                                 np.zeros((len(mean_q), 5)))
            rows.append({"conformer": index,
                         "energy": float(entry["data"]["energy"]),
                         "conformer_rrmse": float(rrmse(entry["stats"], x)),
                         "mean_charge_rrmse": float(rrmse(entry["stats"], xm)),
                         "common_fit_rrmse": float(rrmse(entry["stats"], xc)),
                         "charges": entry["charges"].tolist()})
        records[name] = {"mean_charges": mean_q.tolist(),
                         "common_fit_charges": common_q.tolist(),
                         "charge_rms": np.sqrt(np.mean((q - mean_q) ** 2, axis=0)).tolist(),
                         "charge_max": np.max(np.abs(q - mean_q), axis=0).tolist(),
                         "mean_conformer_rrmse": float(np.mean([r["conformer_rrmse"] for r in rows])),
                         "mean_charge_rrmse": float(np.mean([r["mean_charge_rrmse"] for r in rows])),
                         "common_fit_rrmse": float(np.mean([r["common_fit_rrmse"] for r in rows])),
                         "conformers": rows}
        print(name, "charge RMS", records[name]["charge_rms"],
              "ESP conformer/mean", records[name]["mean_conformer_rrmse"],
              records[name]["mean_charge_rrmse"], flush=True)

    target = HERE / "results" / "conformations.json"
    target.write_text(json.dumps(records, indent=1))
    lines = ["# B4 构象固定电荷代价", "",
             "每个构象单独做 DDEC6 分区；固定电荷取构象平均。ESP 使用各构象自己的 QM 势与加权统计。", "",
             "| 分子 | 构象数 | 原子电荷 RMS 最大 / e | 构象专用电荷 RRMSE | 平均固定电荷 RRMSE | 联合拟合固定电荷 RRMSE |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, record in records.items():
        lines.append(f"| {name} | {len(record['conformers'])} | {max(record['charge_rms']):.5f} | "
                     f"{record['mean_conformer_rrmse']:.3%} | {record['mean_charge_rrmse']:.3%} | "
                     f"{record['common_fit_rrmse']:.3%} |")
    (HERE / "results" / "conformations.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"qm": qm, "engine": engine}[sys.argv[1]](Path(sys.argv[2]))
