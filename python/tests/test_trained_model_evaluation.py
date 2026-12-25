import importlib.util
import json
from pathlib import Path

import numpy as np

from densityforge.esp import accumulate, feature_matrix


def _evaluation_module():
    path = (Path(__file__).resolve().parents[2] / "experiments" /
            "2026-12-24_atom_centered" / "evaluate_trained_models.py")
    spec = importlib.util.spec_from_file_location("densityforge_trained_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_average_multipoles_applies_conformer_then_equivalence_average():
    module = _evaluation_module()

    class Output:
        def __init__(self, q, mu, quad):
            self.charges = np.asarray(q)
            self.dipoles = np.asarray(mu)
            self.quadrupoles = np.asarray(quad)

    outputs = [Output([0.0, 2.0, 4.0], [[1, 2, 3], [3, 4, 5], [5, 6, 7]],
                      np.arange(15).reshape(3, 5)),
               Output([2.0, 4.0, 6.0], [[3, 4, 5], [5, 6, 7], [7, 8, 9]],
                      np.arange(15, 30).reshape(3, 5))]
    q, mu, quad = module.average_multipoles(outputs, module.equivalence_matrix(3, [[0, 1]]))
    np.testing.assert_allclose(q, [2.0, 2.0, 5.0])
    np.testing.assert_allclose(mu[:2], [[3, 4, 5], [3, 4, 5]])
    np.testing.assert_allclose(mu[2], [6, 7, 8])
    np.testing.assert_allclose(quad[:2], np.broadcast_to(np.arange(10.0, 15.0), (2, 5)))
    np.testing.assert_allclose(quad[2], np.arange(17.5, 22.5))


def test_model_vector_masks_unused_multipoles():
    module = _evaluation_module()
    q, mu, quad = np.array([1.0]), np.array([[2.0, 3.0, 4.0]]), np.arange(5.0)[None, :]
    np.testing.assert_array_equal(module.model_vector(q, mu, quad, "L0"), [1, 0, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(module.model_vector(q, mu, quad, "L1"), [1, 2, 3, 4, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(module.model_vector(q, mu, quad, "L2"), [1, 2, 3, 4, 0, 1, 2, 3, 4])


def test_model_vector_preserves_atom_major_layout():
    module = _evaluation_module()
    q = np.array([1.0, 2.0])
    mu = np.array([[3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    quad = np.arange(10.0).reshape(2, 5)
    expected = np.concatenate(([1, 3, 4, 5, 0, 1, 2, 3, 4],
                               [2, 6, 7, 8, 5, 6, 7, 8, 9]))
    np.testing.assert_array_equal(module.model_vector(q, mu, quad, "L2"), expected)


def test_joint_multipole_fit_recovers_exact_linear_model():
    module = _evaluation_module()
    centers = np.array([[0.0, 0.0, 0.0], [1.4, 0.2, -0.1]])
    rng = np.random.default_rng(17)
    points = rng.normal(size=(40, 3)) + centers.mean(axis=0)
    weights = np.linspace(0.5, 1.5, len(points))
    total_charge = 0.3
    for model in ("L0*", "L1*", "L2*"):
        target = np.zeros(18)
        target[::9] = [0.1, 0.2]
        if model.startswith("L1") or model.startswith("L2"):
            target[1::9], target[2::9], target[3::9] = [0.3, -0.2], [0.4, 0.1], [-0.5, 0.2]
        if model.startswith("L2"):
            target[4::9], target[5::9], target[6::9] = [0.2, -0.1], [-0.3, 0.4], [0.5, -0.2]
            target[7::9], target[8::9] = [0.6, -0.4], [-0.7, 0.3]
        potential = feature_matrix(points, centers) @ target
        stats = accumulate(points, potential, centers, weights)
        fitted = module.fit_model(stats, total_charge, model)
        np.testing.assert_allclose(fitted, target, atol=2e-12)
        np.testing.assert_allclose(fitted[::9].sum(), total_charge, atol=2e-12)


def test_penetration_fit_keeps_fixed_charge_column_zero():
    module = _evaluation_module()
    centers = np.array([[0.0, 0.0, 0.0], [1.4, 0.2, -0.1]])
    rng = np.random.default_rng(23)
    points = rng.normal(size=(40, 3)) + centers.mean(axis=0)
    target = np.zeros(18)
    target[1::9], target[2::9], target[3::9] = [0.3, -0.2], [0.4, 0.1], [-0.5, 0.2]
    target[4::9], target[5::9], target[6::9] = [0.2, -0.1], [-0.3, 0.4], [0.5, -0.2]
    target[7::9], target[8::9] = [0.6, -0.4], [-0.7, 0.3]
    potential = feature_matrix(points, centers) @ target
    stats = accumulate(points, potential, centers, charge_features=np.zeros((len(points), 2)))
    fitted = module.fit_model(stats, 0.3, "L2+P*")
    np.testing.assert_allclose(fitted, target, atol=2e-12)
    np.testing.assert_array_equal(fitted[::9], 0.0)


def test_trained_model_ladder_result_schema():
    path = (Path(__file__).resolve().parents[2] / "experiments" /
            "2026-12-24_atom_centered" / "results" / "trained_model_ladder.json")
    if not path.exists():
        return
    result = json.loads(path.read_text())
    training_path = path.with_name("training_params.json")
    training = json.loads(training_path.read_text())
    assert result["models"] == ["L0", "L0*", "L1", "L1*", "L2", "L2*", "L2+P", "L2+P*"]
    assert set(result["molecules"]) == set(training["molecules"])
    for split in ("train", "holdout"):
        names = set(training[f"{split}_names"])
        assert {name for name, row in result["molecules"].items() if row["split"] == split} == names
    for row in result["molecules"].values():
        assert abs(row["default_charge_sum_error"]) < 1e-10
        assert abs(row["trained_charge_sum_error"]) < 1e-10
        for params in ("default", "trained"):
            for model in result["models"]:
                assert np.isfinite(row[params][model]["mean"])
                assert len(row[params][model]["conformers"]) == row["conformers"]
