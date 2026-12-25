"""Evaluate B6 partition parameters across the ESP multipole model ladder.

usage: evaluate_trained_models.py WORKDIR

QM inputs are the same NAME.npz/esp_NAME.npz and b4_NAME_*.npz files used by
train_params.py.  B4 files must contain points, weights, and potential so the
parameter-dependent spherical penetration term can be rebuilt.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_TRAINING_PATH = HERE / "train_params.py"
_SPEC = importlib.util.spec_from_file_location("densityforge_train_params", _TRAINING_PATH)
_TRAINING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TRAINING)
GROUPS, HOLDOUT, equivalence_matrix = _TRAINING.GROUPS, _TRAINING.HOLDOUT, _TRAINING.equivalence_matrix
GENERATED_REF = ROOT / "reference" / "generated_atomic_densities"
MODELS = ("L0", "L0*", "L1", "L1*", "L2", "L2*", "L2+P", "L2+P*")
BASE_MODELS = ("L0", "L1", "L2", "L2+P")


def load_datasets(work):
    geometries = json.loads((HERE / "geometries.json").read_text())
    datasets = {}
    for name in sorted(geometries):
        data = dict(np.load(work / f"{name}.npz"))
        esp = dict(np.load(work / f"esp_{name}.npz", allow_pickle=True))
        datasets[name] = {"conformers": [data], "esp": [esp]}
    for name in ("ethylene_glycol", "nma"):
        paths = sorted(work.glob(f"b4_{name}_*.npz"))
        if not paths:
            raise FileNotFoundError(f"missing B4 conformers for {name}")
        entries = [dict(np.load(path)) for path in paths]
        for index, entry in enumerate(entries):
            missing = {"points", "weights", "potential"} - set(entry)
            if missing:
                raise FileNotFoundError(
                    f"{paths[index]} lacks {sorted(missing)}; regenerate B4 QM data")
        datasets[name] = {"conformers": entries, "esp": entries}
    for name, dataset in datasets.items():
        first = dataset["conformers"][0]
        dataset["Z"] = np.asarray(first["Z"])
        dataset["n_electrons"] = float(first["n_electrons"])
        dataset["E"] = equivalence_matrix(len(dataset["Z"]), GROUPS.get(name, []))
    return datasets


def average_multipoles(outputs, equivalence):
    """Conformer-average multipoles, then average chemically equivalent atoms."""
    charges = equivalence @ np.mean([np.asarray(o.charges) for o in outputs], axis=0)
    dipoles = equivalence @ np.mean([np.asarray(o.dipoles) for o in outputs], axis=0)
    quadrupoles = equivalence @ np.mean([np.asarray(o.quadrupoles) for o in outputs], axis=0)
    return charges, dipoles, quadrupoles


def model_vector(charges, dipoles, quadrupoles, model):
    charges = np.asarray(charges)
    blocks = np.zeros((len(charges), 9))
    blocks[:, 0] = charges
    if model.startswith("L1") or model.startswith("L2"):
        blocks[:, 1:4] = dipoles
    if model.startswith("L2"):
        blocks[:, 4:9] = quadrupoles
    return blocks.ravel()


def sum_stats(stats):
    return type(stats[0])(sum(s.G for s in stats), sum(s.g for s in stats),
                          float(sum(s.s for s in stats)), float(sum(s.weight for s in stats)),
                          float(np.sqrt(sum(s.s for s in stats) / sum(s.weight for s in stats))))


def fit_model(stats, total_charge, model):
    """Joint constrained multipole fit used as an upper-bound control."""
    from densityforge.esp import constrained_least_squares

    n_atoms = stats.G.shape[0] // 9
    if model == "L0*":
        indices = np.arange(0, 9 * n_atoms, 9)
    elif model == "L1*":
        indices = np.concatenate([np.arange(9 * a, 9 * a + 4) for a in range(n_atoms)])
    elif model == "L2*":
        indices = np.arange(9 * n_atoms)
    elif model == "L2+P*":
        # The penetration model replaces the charge column with a fixed,
        # parameter-dependent spherical potential; only multipoles are fitted.
        indices = np.concatenate([np.arange(9 * a + 1, 9 * a + 9) for a in range(n_atoms)])
    else:
        raise ValueError(f"not a fitted model: {model}")
    reduced = type(stats)(stats.G[np.ix_(indices, indices)], stats.g[indices], stats.s,
                          stats.weight, stats.potential_rms)
    if model == "L2+P*":
        fitted = np.linalg.solve(reduced.G, reduced.g)
    else:
        charge_indices = np.flatnonzero(indices % 9 == 0)
        fitted = constrained_least_squares(reduced, total_charge, charge_indices)
    vector = np.zeros(9 * n_atoms)
    vector[indices] = fitted
    return vector


def evaluate_parameters(dataset, grid, table, params):
    import jax.numpy as jnp
    from densityforge.esp import ESPStats, accumulate, rrmse
    from densityforge.multipoles import multipoles, spherical_potential
    from densityforge.response import charges

    outputs, stats, penetration_stats = [], [], []
    for data, esp in zip(dataset["conformers"], dataset["esp"]):
        result, _ = charges(data, grid, table, params=params)
        outputs.append(multipoles(data, grid, table, result=result))
        stats.append(ESPStats(esp["G"], esp["g"], float(esp["s"]), float(esp["weight"]),
                              float(esp["potential_rms"])))
        radii = np.linalg.norm(esp["points"][:, None, :] - esp["R"][None, :, :], axis=-1).T
        potential = np.asarray(spherical_potential(result, jnp.asarray(esp["Z"]),
                                                   jnp.asarray(radii), grid))
        residual = esp["potential"] - potential.sum(axis=0)
        pstats = accumulate(esp["points"], residual, esp["R"], esp["weights"],
                            charge_features=np.zeros_like(potential.T))
        penetration_stats.append(ESPStats(pstats.G, pstats.g, pstats.s, pstats.weight,
                                          stats[-1].potential_rms))

    q, mu, quad = average_multipoles(outputs, dataset["E"])
    vectors = {model: model_vector(q, mu, quad, model) for model in BASE_MODELS}
    total_charge = float(dataset["Z"].sum() - dataset["n_electrons"])
    vectors["L0*"] = fit_model(sum_stats(stats), total_charge, "L0*")
    vectors["L1*"] = fit_model(sum_stats(stats), total_charge, "L1*")
    vectors["L2*"] = fit_model(sum_stats(stats), total_charge, "L2*")
    vectors["L2+P*"] = fit_model(sum_stats(penetration_stats), total_charge, "L2+P*")

    values = {}
    for model in MODELS:
        selected = penetration_stats if model.startswith("L2+P") else stats
        per_conformer = [float(rrmse(s, vectors[model])) for s in selected]
        values[model] = {"mean": float(np.mean(per_conformer)), "conformers": per_conformer}
    return values, q


def main(work):
    from densityforge import load_reference, make_grid
    from densityforge.ddec6 import DEFAULT

    training = json.loads((HERE / "results" / "training_params.json").read_text())
    grid = make_grid(100, 302)
    datasets = load_datasets(work)
    records = {}
    for name, dataset in datasets.items():
        table = load_reference(GENERATED_REF, dataset["Z"], grid)
        default, default_q = evaluate_parameters(dataset, grid, table, DEFAULT)
        trained, trained_q = evaluate_parameters(dataset, grid, table,
                                                 type(DEFAULT)(*training["trained_params"]))
        expected = training["molecules"][name]
        for model, key in (("L0", "default_rrmse"), ("L0*", "l0star_rrmse")):
            if not np.isclose(default[model]["mean"], expected[key], rtol=0.0, atol=1e-10):
                raise RuntimeError(f"{name}: {model} disagrees with B6 result")
        if not np.isclose(trained["L0"]["mean"], expected["trained_rrmse"],
                          rtol=0.0, atol=1e-10):
            raise RuntimeError(f"{name}: trained L0 disagrees with B6 result")
        records[name] = {"split": "holdout" if name in HOLDOUT else "train",
                         "conformers": len(dataset["conformers"]),
                         "default": default, "trained": trained,
                         "default_charge_sum_error": float(default_q.sum() -
                                                           (dataset["Z"].sum() - dataset["n_electrons"])),
                         "trained_charge_sum_error": float(trained_q.sum() -
                                                           (dataset["Z"].sum() - dataset["n_electrons"]))}
        print(name, {model: (default[model]["mean"], trained[model]["mean"])
                     for model in BASE_MODELS}, flush=True)

    summary = {}
    for split in ("train", "holdout"):
        names = [name for name, row in records.items() if row["split"] == split]
        summary[split] = {}
        for model in MODELS:
            summary[split][model] = {
                "default": float(np.mean([records[name]["default"][model]["mean"] for name in names])),
                "trained": float(np.mean([records[name]["trained"][model]["mean"] for name in names]))}
            summary[split][model]["delta"] = summary[split][model]["trained"] - summary[split][model]["default"]

    output = {"default_params": list(DEFAULT), "trained_params": training["trained_params"],
              "reference": str(GENERATED_REF.relative_to(ROOT)), "models": MODELS,
              "validation": {"b6_l0_match_atol": 1e-10,
                             "max_default_charge_sum_error": max(
                                 abs(row["default_charge_sum_error"]) for row in records.values()),
                             "max_trained_charge_sum_error": max(
                                 abs(row["trained_charge_sum_error"]) for row in records.values())},
              "summary": summary, "molecules": records}
    target = HERE / "results" / "trained_model_ladder.json"
    target.write_text(json.dumps(output, indent=1))

    lines = ["# B6 后续：训练参数在多极/电荷穿透模型上的迁移", "",
             "每个构象先分区，再对构象平均多极并对等价原子平均；共同多极在所有构象上评估。",
             "本表使用 B5 独立参考库和默认论文模式，与 B3 使用 Chargemol 库/compat 模式的绝对值不可直接比较。",
             "L2+P 用球对称原子势替换点电荷单极项。带 `*` 的模型是共同多极的联合最小二乘控制。", "",
             "L2+P* 的残差含当前分区参数产生的球对称势，因此它只是该参数集内的拟合控制，不是跨参数固定上限。", "",
             "| 集合 | 模型 | 默认参数 | 训练参数 | 变化 / 百分点 |",
             "|---|---|---:|---:|---:|"]
    for split in ("train", "holdout"):
        for model in MODELS:
            row = summary[split][model]
            lines.append(f"| {split} | {model} | {row['default']:.3%} | {row['trained']:.3%} | "
                         f"{100 * row['delta']:+.3f} |")
    lines += ["", "## 结论", "",
              "- L0 训练收益没有均匀迁移到多极模型：训练集 L1/L2/L2+P 分别变化 "
              f"{100 * summary['train']['L1']['delta']:+.3f} / "
              f"{100 * summary['train']['L2']['delta']:+.3f} / "
              f"{100 * summary['train']['L2+P']['delta']:+.3f} 个百分点；留出集 L1 变差 "
              f"{100 * summary['holdout']['L1']['delta']:+.3f} 个百分点。",
              "- 水分子是明确反例：L0 从 13.811% 降到 11.055%，但 L1/L2/L2+P 分别从 "
              "8.450%/4.192%/3.279% 变为 10.973%/4.374%/3.696%。",
              "- 留出集 L2+P* 为 1.839%，明显低于固定分区多极的 8.792%，说明模型仍有拟合空间；"
              "但当前参数是按 L0 目标训练的，不能据此宣称已适配 L2+P。",
              "- 若后续选择 L2+P 作为力场接口，应直接以该模型的目标重新训练和选择参数，并扩大 QM 级别与分子集验证；"
              "在当前结果前不升级 v0。", ""]
    lines += ["", "## 逐分子：默认参数 → 训练参数", "",
              "| 分子 | L0 | L1 | L2 | L2+P |", "|---|---:|---:|---:|---:|"]
    for name, row in records.items():
        cells = [f"{row['default'][model]['mean']:.3%} → {row['trained'][model]['mean']:.3%}"
                 for model in BASE_MODELS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"完整逐构象结果见 `{target.name}`。", ""]
    (HERE / "results" / "trained_model_ladder.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work)
