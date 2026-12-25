import importlib.util
from pathlib import Path

import numpy as np

from densityforge.esp import ESPStats, feature_matrix


def _training_module():
    path = Path(__file__).resolve().parents[2] / "experiments" / "2026-12-24_atom_centered" / "train_params.py"
    spec = importlib.util.spec_from_file_location("densityforge_train_params", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_equivalence_matrix_averages_only_requested_groups():
    module = _training_module()
    matrix = module.equivalence_matrix(5, [[0, 1], [2, 3, 4]])
    np.testing.assert_allclose(matrix @ np.arange(5.0), [0.5, 0.5, 3.0, 3.0, 3.0])
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)


def test_l0star_joint_fit_respects_charge_and_beats_arbitrary_charge():
    module = _training_module()
    centers = np.array([[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.5, 1.1, 0.3]])
    rng = np.random.default_rng(21)
    points = rng.normal(size=(80, 3)) + centers.mean(axis=0)
    target_q = np.array([-0.4, 0.1, 0.3])
    potential = feature_matrix(points, centers)[:, ::9] @ target_q
    weights = rng.uniform(0.5, 1.5, size=len(points))
    A = feature_matrix(points, centers)
    G, g = A.T @ (weights[:, None] * A), A.T @ (weights * potential)
    s = float(weights @ (potential**2))
    ds = {"G": G[None, :, :], "g": g[None, :], "s": np.array([s]),
          "weight": np.array([weights.sum()]),
          "potential_rms": np.array([np.sqrt(s / weights.sum())]),
          "Z": np.array([6, 1, 1])}
    ds["n_electrons"] = float(ds["Z"].sum())
    value, q, _ = module.l0star(ds)
    np.testing.assert_allclose(q.sum(), 0.0, atol=1e-12)
    np.testing.assert_allclose(q, target_q, atol=1e-12)
    assert value < 1e-12
