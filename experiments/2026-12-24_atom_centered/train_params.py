"""B6 train the five partition parameters against conformer-averaged ESP.

usage: train_params.py WORKDIR
The optimisation uses fixed default kappa schedules.  Final metrics are
recomputed with fresh schedules at the default and trained parameters.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "python"))
from densityforge import load_reference, make_grid
from densityforge.ddec6 import DEFAULT, Params, partition
from densityforge.esp import ESPStats, constrained_least_squares, rrmse
from densityforge.response import charges

GENERATED_REF = ROOT / "reference" / "generated_atomic_densities"
HOLDOUT = {"water", "chlorobenzene", "dmso", "nitromethane"}
GROUPS = {
    "water": [[1, 2]],
    "methanol": [[2, 3, 4]],
    "formamide": [[3, 4]],
    "acetate": [[2, 3], [4, 5, 6]],
    "methylammonium": [[2, 3, 4], [5, 6, 7]],
    "acetonitrile": [[3, 4, 5]],
    "thiophene": [[0, 4], [1, 2], [5, 8], [6, 7]],
    "chlorobenzene": [[2, 6], [3, 5], [7, 11], [8, 10]],
    "nitromethane": [[2, 3], [4, 5, 6]],
    "dmso": [[0, 2], [4, 5, 6, 7, 8, 9]],
    "fluoromethane": [[2, 3, 4]],
    "ethylene_glycol": [[0, 1], [2, 3], [4, 5, 6, 7], [8, 9]],
    "nma": [[6, 7, 8], [9, 10, 11]],
}


def equivalence_matrix(n, groups):
    matrix = np.eye(n)
    for group in groups:
        for atom in group:
            matrix[atom, group] = 1.0 / len(group)
    return matrix


def load_datasets(work):
    geometries = json.loads((HERE / "geometries.json").read_text())
    grid = make_grid(100, 302)
    datasets = {}
    for name in sorted(geometries):
        data = dict(np.load(work / f"{name}.npz"))
        esp = dict(np.load(work / f"esp_{name}.npz", allow_pickle=True))
        datasets[name] = {"name": name, "conformers": [data],
                          "G": esp["G"][None, :, :], "g": esp["g"][None, :],
                          "s": np.array([float(esp["s"])]),
                          "weight": np.array([float(esp["weight"])]),
                          "potential_rms": np.array([float(esp["potential_rms"])])}
    for name in ("ethylene_glycol", "nma"):
        conformers = [dict(np.load(path)) for path in sorted(work.glob(f"b4_{name}_*.npz"))]
        if not conformers:
            raise FileNotFoundError(f"missing B4 conformers for {name}")
        datasets[name] = {"name": name, "conformers": conformers,
                          "G": np.stack([d["G"] for d in conformers]),
                          "g": np.stack([d["g"] for d in conformers]),
                          "s": np.array([float(d["s"]) for d in conformers]),
                          "weight": np.array([float(d["weight"]) for d in conformers]),
                          "potential_rms": np.array([float(d["potential_rms"]) for d in conformers])}
    for name, ds in datasets.items():
        first = ds["conformers"][0]
        ds["Z"] = np.asarray(first["Z"])
        ds["R"] = np.stack([np.asarray(d["R"]) for d in ds["conformers"]])
        ds["rho"] = np.stack([np.asarray(d["rho"]) for d in ds["conformers"]])
        ds["n_electrons"] = float(first["n_electrons"])
        ds["E"] = equivalence_matrix(len(ds["Z"]), GROUPS.get(name, []))
        ds["table"] = load_reference(GENERATED_REF, ds["Z"], grid)
        schedules = [charges(d, grid, ds["table"])[1] for d in ds["conformers"]]
        if any(schedule != schedules[0] for schedule in schedules[1:]):
            raise RuntimeError(f"{name}: conformers have different default kappa schedules")
        ds["schedule"] = schedules[0]
    return grid, datasets


def make_loss(ds, grid):
    import jax
    import jax.numpy as jnp

    Z = jnp.asarray(ds["Z"])
    R = jnp.asarray(ds["R"])
    rho = jnp.asarray(ds["rho"])
    E = jnp.asarray(ds["E"])
    G = jnp.asarray(ds["G"])
    g = jnp.asarray(ds["g"])
    s = jnp.asarray(ds["s"])
    table, schedule = ds["table"], ds["schedule"]
    n_electrons = ds["n_electrons"]

    def loss(theta):
        params = Params(*theta)
        q = jax.vmap(lambda r, d: partition(Z, r, d, grid, table, n_electrons,
                                            params, schedule).charges)(R, rho)
        qbar = E @ jnp.mean(q, axis=0)
        x = jnp.zeros(9 * len(ds["Z"])).at[::9].set(qbar)
        error = jnp.einsum("i,cij,j->c", x, G, x) - 2 * jnp.einsum("ci,i->c", g, x) + s
        return jnp.mean(error / s)

    return jax.jit(jax.value_and_grad(loss))


def charge_vector(q):
    x = np.zeros(9 * len(q))
    x[::9] = q
    return x


def evaluate(ds, grid, theta, fresh=True):
    params = Params(*theta)
    q = []
    for data in ds["conformers"]:
        if fresh:
            result, _ = charges(data, grid, ds["table"], params=params)
        else:
            result = partition(np.asarray(data["Z"]), np.asarray(data["R"]),
                               np.asarray(data["rho"]), grid, ds["table"],
                               ds["n_electrons"], params, ds["schedule"])
        q.append(np.asarray(result.charges))
    qbar = ds["E"] @ np.mean(q, axis=0)
    x = charge_vector(qbar)
    values = [float(rrmse(ESPStats(ds["G"][i], ds["g"][i], ds["s"][i],
                                   ds["weight"][i], ds["potential_rms"][i]), x))
              for i in range(len(q))]
    return float(np.mean(values)), qbar, values


def l0star(ds):
    total = ESPStats(ds["G"].sum(axis=0), ds["g"].sum(axis=0), float(ds["s"].sum()),
                     float(ds["weight"].sum()),
                     float(np.sqrt(ds["s"].sum() / ds["weight"].sum())))
    qidx = np.arange(0, total.G.shape[0], 9)
    qstats = ESPStats(total.G[np.ix_(qidx, qidx)], total.g[qidx], total.s,
                      total.weight, total.potential_rms)
    total_charge = float(np.sum(ds["Z"]) - ds["n_electrons"])
    q = constrained_least_squares(qstats, total_charge, charge_indices=np.arange(len(qidx)))
    x = charge_vector(q)
    values = [float(rrmse(ESPStats(ds["G"][i], ds["g"][i], ds["s"][i],
                                   ds["weight"][i], ds["potential_rms"][i]), x))
              for i in range(len(ds["s"]))]
    return float(np.mean(values)), q, values


def main(work):
    grid, datasets = load_datasets(work)
    train = [name for name in datasets if name not in HOLDOUT]
    holdout = [name for name in datasets if name in HOLDOUT]
    losses = {name: make_loss(datasets[name], grid) for name in train}
    theta0 = np.array(DEFAULT, dtype=float)

    # Independent directional finite-difference check on one training molecule.
    name = train[0]
    value, gradient = losses[name](theta0)
    direction = np.array([0.3, -0.2, 0.1, 0.4, -0.3])
    direction /= np.linalg.norm(direction)
    step = 1e-5
    fd = (losses[name](theta0 + step * direction)[0] -
          losses[name](theta0 - step * direction)[0]) / (2 * step)
    ad = float(np.dot(gradient, direction))
    if not np.isclose(ad, fd, rtol=2e-4, atol=2e-8):
        raise RuntimeError(f"gradient check failed: AD={ad}, FD={fd}")
    print("gradient check", name, "AD", ad, "FD", fd, flush=True)

    calls = 0

    def objective(theta):
        nonlocal calls
        values, gradients = [], []
        for name in train:
            value, gradient = losses[name](theta)
            values.append(float(value))
            gradients.append(np.asarray(gradient))
        calls += 1
        mean_value = float(np.mean(values))
        mean_gradient = np.mean(gradients, axis=0)
        if calls == 1 or calls % 10 == 0:
            print("call", calls, "loss", mean_value, "theta", theta, flush=True)
        return mean_value, mean_gradient

    bounds = [(0.2, 0.95), (1.0, 8.0), (0.02, 0.8), (0.3, 4.0), (0.3, 6.0)]
    start = time.perf_counter()
    fit = minimize(objective, theta0, method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"maxiter": 80, "ftol": 1e-12, "gtol": 1e-8, "maxls": 30})
    elapsed = time.perf_counter() - start
    theta = fit.x
    print("optimizer", fit.success, fit.message, "calls", calls, "seconds", elapsed,
          "theta", theta, flush=True)

    records = {}
    for name in datasets:
        default, _, _ = evaluate(datasets[name], grid, theta0, fresh=True)
        trained, _, _ = evaluate(datasets[name], grid, theta, fresh=True)
        baseline, _, _ = l0star(datasets[name])
        records[name] = {"split": "holdout" if name in HOLDOUT else "train",
                         "default_rrmse": default, "trained_rrmse": trained,
                         "l0star_rrmse": baseline,
                         "conformers": len(datasets[name]["s"])}
        print(name, records[name], flush=True)

    summary = {}
    for split, names in (("train", train), ("holdout", holdout)):
        summary[split] = {key: float(np.mean([records[name][key] for name in names]))
                          for key in ("default_rrmse", "trained_rrmse", "l0star_rrmse")}
    output = {"model": "DensityForge learned partition v0", "default_params": list(theta0),
              "trained_params": theta.tolist(), "bounds": bounds, "optimizer": str(fit.message),
              "calls": calls, "seconds": elapsed, "gradient_check": {"ad": ad, "fd": float(fd)},
              "train_names": train, "holdout_names": holdout, "summary": summary,
              "molecules": records}
    (HERE / "results" / "training_params.json").write_text(json.dumps(output, indent=1))
    lines = ["# B6 分区参数训练", "",
             "训练损失：分子内构象平均电荷、等价原子平均后，在所有构象 ESP 二次型上的归一化误差均值。",
             "优化使用默认 κ 分支；表中默认/训练参数均用新 κ 分支重新评估。改参数后的模型不称为 DDEC6。", "",
             "| 分子 | 划分 | 构象数 | 默认参数 | 训练参数 | L0* |",
             "|---|---|---:|---:|---:|---:|"]
    for name, row in records.items():
        lines.append(f"| {name} | {row['split']} | {row['conformers']} | "
                     f"{row['default_rrmse']:.3%} | {row['trained_rrmse']:.3%} | {row['l0star_rrmse']:.3%} |")
    lines += ["", "| 汇总 | 默认参数 | 训练参数 | L0* |", "|---|---:|---:|---:|"]
    for split in ("train", "holdout"):
        row = summary[split]
        lines.append(f"| {split} | {row['default_rrmse']:.3%} | {row['trained_rrmse']:.3%} | {row['l0star_rrmse']:.3%} |")
    lines += ["", f"默认参数：`{theta0.tolist()}`", f"训练参数：`{theta.tolist()}`",
              f"梯度检查：AD `{ad:.8e}`，中心差分 `{float(fd):.8e}`。",
              "`spherical_weight` 达到上界 0.8；留出集平均改善但氯苯变差，当前结果仅作为 v0 原型。", ""]
    (HERE / "results" / "training_params.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
