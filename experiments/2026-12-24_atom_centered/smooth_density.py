"""Algorithm check on Gaussian densities that both discretisations integrate accurately.

Chargemol values: docs/CPP_DDEC6_STATUS.md section 2.1 (scripts/validate_cpp_ddec6_cases.py).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import jax.numpy as jnp
from densityforge import atom_points, find_schedule, load_reference, make_grid
from shell_emulation import REF

CASES = {
    "neutral_hf": ([9, 1], [[0, 0, 0], [0, 0, 1.8]], [9.0, 1.0], [-0.019170, 0.019170]),
    "cation_h3": ([1, 1, 1], [[-0.9, 0, 0], [0.9, 0, 0], [0, 1.2, 0]], [0.8, 0.8, 0.4],
                  [0.201404, 0.201404, 0.597192]),
}
for name, (Z, R, pops, official) in CASES.items():
    R = jnp.asarray(R, float)
    for n_rad, n_ang in ((100, 302), (200, 302), (200, 770)):
        grid = make_grid(n_rad, n_ang)
        points = atom_points(R, grid)
        rho = sum(n * (1.2 / np.pi) ** 1.5 * jnp.exp(-1.2 * jnp.sum((points - c) ** 2, -1))
                  for n, c in zip(pops, R))
        table = load_reference(REF, Z, grid)
        result, schedule = find_schedule(np.array(Z), R, rho, grid, table, sum(pops))
        q = np.asarray(result.charges)
        print(name, n_rad, n_ang, np.round(q, 6), "Chargemol", official,
              f"max diff {np.abs(q - official).max():.1e}", flush=True)
