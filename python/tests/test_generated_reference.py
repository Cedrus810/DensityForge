from pathlib import Path

import numpy as np

from densityforge import load_reference, make_grid
from densityforge.reference import _prepare, _shell_volumes


def test_generated_reference_library_is_complete_and_normalized():
    root = Path(__file__).resolve().parents[2] / "reference" / "generated_atomic_densities"
    grid = make_grid(100, 302)
    Z = np.array([1, 6, 7, 8, 9, 16, 17])
    table = load_reference(root, Z, grid)
    density = np.asarray(table.density)
    assert density.shape == (7, 6, 100)
    assert np.all(np.isfinite(density)) and np.all(density > 0)
    np.testing.assert_array_equal(np.asarray(table.q_min), np.full(7, -1.0))
    np.testing.assert_array_equal(np.asarray(table.q_max), [1, 4, 4, 3, 2, 4, 3])
    volume = _shell_volumes(grid.rcut, 100)
    for path in root.glob("c2_*.txt"):
        text = path.read_text()
        electrons = int(text.split("electron count =")[1].split()[0])
        raw = np.array(text.lower().split("density in atomic units:")[1].split(), dtype=float)
        prepared = _prepare(raw, electrons, volume)
        np.testing.assert_allclose(volume @ prepared, electrons, rtol=0, atol=1e-10)
