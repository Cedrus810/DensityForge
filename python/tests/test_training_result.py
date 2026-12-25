import json
from pathlib import Path

import numpy as np


def test_training_result_has_disjoint_split_and_valid_parameters():
    path = Path(__file__).resolve().parents[2] / "experiments" / "2026-12-24_atom_centered" / "results" / "training_params.json"
    if not path.exists():
        return
    result = json.loads(path.read_text())
    train = set(result["train_names"])
    holdout = set(result["holdout_names"])
    assert train.isdisjoint(holdout)
    assert set(result["molecules"]) == train | holdout
    params = np.array(result["trained_params"])
    assert params.shape == (5,) and np.all(np.isfinite(params))
    for value, (lower, upper) in zip(params, result["bounds"]):
        assert lower <= value <= upper
    assert np.isfinite(result["gradient_check"]["ad"])
    assert np.isfinite(result["gradient_check"]["fd"])
    for split in ("train", "holdout"):
        for key in ("default_rrmse", "trained_rrmse", "l0star_rrmse"):
            assert np.isfinite(result["summary"][split][key])
