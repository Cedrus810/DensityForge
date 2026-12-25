"""B2/B3 benchmark: streaming ESP statistics and the multipole model ladder.

qm:     esp_benchmark.py qm WORKDIR       (PySCF environment)
engine: esp_benchmark.py engine WORKDIR   (JAX environment)
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from densityforge.quadrature import make_grid

WORK = Path(sys.argv[2])
REF = Path("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities")
GEOMETRIES = json.loads((HERE / "geometries.json").read_text())
NAMES = sorted(GEOMETRIES)


def qm():
    import pyscf
    from densityforge.pyscf_esp import qm_statistics, surface_points

    WORK.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        start = time.perf_counter()
        entry = GEOMETRIES[name]
        mol = pyscf.M(atom=entry["atoms"], basis="def2-svp", charge=entry["charge"], verbose=0)
        mf = mol.RKS(xc="b3lyp")
        mf.conv_tol = 1e-10
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{name}: SCF not converged")
        centers = mol.atom_coords()
        symbols = [a[0] for a in entry["atoms"]]
        points, weights, owner = surface_points(centers, symbols)
        result = qm_statistics(mf, points, weights, exact=name in ("water", "formamide"))
        stats = result["stats"]
        np.savez(WORK / f"esp_{name}.npz", G=stats.G, g=stats.g, s=stats.s,
                 weight=stats.weight, potential_rms=stats.potential_rms,
                 points=points, weights=weights, owner=owner, R=centers, Z=mol.atom_charges(),
                 potential=result["potential"],
                 fit_max_error=np.nan if result["fit_max_error"] is None else result["fit_max_error"],
                 fit_rms_error=np.nan if result["fit_rms_error"] is None else result["fit_rms_error"],
                 seconds=time.perf_counter()-start,
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        print(name, f"{time.perf_counter()-start:.2f}s", "fit RMS", result["fit_rms_error"], flush=True)


def engine():
    import jax.numpy as jnp
    from densityforge import load_reference
    from densityforge.esp import (ESPStats, accumulate, constrained_least_squares,
                                  pack_multipoles, rrmse)
    from densityforge.multipoles import multipoles, spherical_potential
    from densityforge.response import charges

    grid = make_grid(100, 302)
    records = {}
    for name in NAMES:
        start = time.perf_counter()
        data = dict(np.load(WORK / f"{name}.npz"))
        esp = dict(np.load(WORK / f"esp_{name}.npz", allow_pickle=True))
        table = load_reference(REF, data["Z"], grid)
        result, schedule = charges(data, grid, table, chargemol_compat=True)
        out = multipoles(data, grid, table, schedule=schedule, result=result, chargemol_compat=True)
        # feature_matrix uses atom-major blocks [q, mu_x, mu_y, mu_z, Q(5)].
        x = pack_multipoles(out.charges, out.dipoles, out.quadrupoles)
        stats = ESPStats(esp["G"], esp["g"], float(esp["s"]), float(esp["weight"]),
                         float(esp["potential_rms"]))
        qidx = np.arange(0, len(x), 9)
        qstats = ESPStats(stats.G[np.ix_(qidx, qidx)], stats.g[qidx], stats.s,
                          stats.weight, stats.potential_rms)
        qstar = constrained_least_squares(qstats, float(GEOMETRIES[name]["charge"]),
                                          charge_indices=np.arange(len(qidx)))
        x0, x0star = np.zeros_like(x), np.zeros_like(x)
        x1 = np.zeros_like(x)
        x0[qidx], x0star[qidx] = x[qidx], qstar
        l1idx = np.concatenate([np.arange(9*a, 9*a+4) for a in range(len(qidx))])
        x1[l1idx] = x[l1idx]

        points, R, Z = esp["points"], esp["R"], esp["Z"]
        radii = np.linalg.norm(points[:, None, :] - R[None, :, :], axis=-1).T
        vpen = np.asarray(spherical_potential(result, jnp.asarray(Z), jnp.asarray(radii), grid))
        residual = esp["potential"] - vpen.sum(axis=0)
        pstats = accumulate(points, residual, R, esp["weights"],
                            charge_features=np.zeros_like(vpen.T))
        pstats = ESPStats(pstats.G, pstats.g, pstats.s, pstats.weight, stats.potential_rms)
        values = {"L0": float(rrmse(stats, x0)), "L0*": float(rrmse(stats, x0star)),
                  "L1": float(rrmse(stats, x1)), "L2": float(rrmse(stats, x)),
                  "L2+P": float(rrmse(pstats, x))}
        fit_value = np.asarray(esp["fit_rms_error"]).item()
        records[name] = {"rrmse": values, "charges": np.asarray(out.charges).tolist(),
                         "fit_rms_error": float(fit_value)
                         if fit_value is not None and np.isfinite(fit_value) else None,
                         "seconds": time.perf_counter()-start}
        print(name, values, flush=True)

    target = HERE / "results" / "esp_model_ladder.json"
    target.write_text(json.dumps(records, indent=1))
    lines = ["# B3 模型阶梯（12 分子）", "",
             "RRMSE = 加权 ESP RMSE / 加权 QM 势 RMS；L2+P 用球对称原子势替换点电荷单极项。", "",
             "| 分子 | L0 | L0* | L1 | L2 | L2+P | QM 拟合 RMS |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        r = records[name]
        v = r["rrmse"]
        fit = "—" if r["fit_rms_error"] is None else f"{r['fit_rms_error']:.2e}"
        lines.append(f"| {name} | {v['L0']:.4%} | {v['L0*']:.4%} | {v['L1']:.4%} | {v['L2']:.4%} | {v['L2+P']:.4%} | {fit} |")
    lines += ["", "## 汇总", "", "| 模型 | 平均 RRMSE | 中位 RRMSE | 最大 RRMSE |",
              "|---|---:|---:|---:|"]
    for model in ("L0", "L0*", "L1", "L2", "L2+P"):
        values = np.array([records[name]["rrmse"][model] for name in NAMES])
        lines.append(f"| {model} | {values.mean():.4%} | {np.median(values):.4%} | {values.max():.4%} |")
    lines += ["", "L2+P 替换单极项而非额外叠加，因此不是 L2 的严格嵌套模型。"
              "球面点已剔除落入其他原子 Bondi 球内的近核点。", ""]
    (HERE / "results" / "esp_model_ladder.md").write_text("\n".join(lines) + "\n")
    bench = ["# B2 密度拟合 ESP 基准", "",
             "辅助基 def2-universal-jkfit；PySCF 侧分块积分，只保留 G/g/s。", "",
             "| 分子 | 表面点 | 拟合 RMS / a.u. | QM+统计耗时 / s | 进程峰值 RSS / MiB |",
             "|---|---:|---:|---:|---:|"]
    for name in NAMES:
        e = dict(np.load(WORK / f"esp_{name}.npz", allow_pickle=True))
        fit = e["fit_rms_error"].item()
        fit_text = "—" if not np.isfinite(fit) else f"{fit:.2e}"
        bench.append(f"| {name} | {len(e['points'])} | {fit_text} | "
                     f"{float(e['seconds']):.2f} | {float(e['peak_rss_mib']):.1f} |")
    bench += ["", "峰值 RSS 是同一 QM 进程处理全部分子时的累计高水位，不是单分子增量。"
              "精确积分对照覆盖水与甲酰胺。", ""]
    (HERE / "results" / "esp_benchmark.md").write_text("\n".join(bench))


if __name__ == "__main__":
    {"qm": qm, "engine": engine}[sys.argv[1]]()
