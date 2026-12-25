"""Radial/angular convergence and orientation dependence (paper mode) on an official ozone WFX.

usage: grid_convergence.py CASE
"""
import sys
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from shell_emulation import REF, ROOT
import jax.numpy as jnp
from densityforge import atom_points, find_schedule, load_reference, make_grid
from densityforge.wfx import density, read_wfx

case = sys.argv[1]
archive = zipfile.ZipFile(ROOT / "reference/chargemol_3.5/chargemol_09_26_2017.zip")
wfn = read_wfx(archive.read("chargemol_09_26_2017/examples_to_run/"
                            f"GAUSSIAN_WFX_ozone{case}_example/ozone{case}.wfx").decode())


def charges(n_rad, n_ang, rotation=np.eye(3)):
    """Rotating the molecule equals rotating the sphere points the other way."""
    grid = make_grid(n_rad, n_ang)
    R = wfn.R @ rotation.T
    rho = density(wfn, np.asarray(atom_points(jnp.asarray(R), grid)) @ rotation)
    table = load_reference(REF, wfn.Z, grid)
    return np.asarray(find_schedule(wfn.Z, jnp.asarray(R), jnp.asarray(rho), grid, table,
                                    wfn.n_electrons)[0].charges)


best = charges(400, 590)
print(case, "reference 400x590", np.round(best, 6), flush=True)
for n_rad, n_ang in ((50, 302), (75, 302), (100, 302), (150, 302), (200, 302), (200, 110), (200, 194), (200, 434)):
    q = charges(n_rad, n_ang)
    turned = [charges(n_rad, n_ang, r) for r in Rotation.random(4, random_state=3).as_matrix()] \
        if (n_rad, n_ang) in ((100, 302), (200, 110), (200, 194), (200, 434)) else []
    text = f" spread over orientations {np.ptp(np.array([q] + turned), axis=0).max():.1e}" if turned else ""
    print(f"{case} {n_rad:4d}x{n_ang:<4d} max error {np.abs(q - best).max():.1e}{text}", flush=True)
