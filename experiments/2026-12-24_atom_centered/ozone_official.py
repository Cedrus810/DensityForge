"""Atom-centred engine on the four official ozone WFX files, paper and compat modes."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from shell_emulation import REF, ROOT
import jax.numpy as jnp
from densityforge import atom_points, find_schedule, load_reference, make_grid
from densityforge.wfx import density, read_wfx
from densityforge.multipoles import multipoles

archive = zipfile.ZipFile(ROOT / "reference/chargemol_3.5/chargemol_09_26_2017.zip")
base = "chargemol_09_26_2017/examples_to_run/GAUSSIAN_WFX_ozone"
grid = make_grid(100, 302)
records = {}
for case in ("+1_PW91", "_singlet_PW91", "_triplet_PW91", "_triplet_CCSD"):
    wfn = read_wfx(archive.read(f"{base}{case}_example/ozone{case}.wfx").decode())
    text = archive.read(f"{base}{case}_example/DDEC6/DDEC6_even_tempered_net_atomic_charges.xyz").decode()
    official_charges = np.array([float(l.split()[4]) for l in text.splitlines()
                                 if l.split()[:1] == ["O"]][:3])
    R = jnp.asarray(wfn.R)
    table = load_reference(REF, wfn.Z, grid)
    rho = jnp.asarray(density(wfn, atom_points(R, grid)))
    q, compat = {}, None
    for mode in (False, True):
        result, schedule = find_schedule(wfn.Z, R, rho, grid, table, wfn.n_electrons,
                                         chargemol_compat=mode)
        q[mode] = np.asarray(result.charges)
        if mode:
            compat = (result, schedule)
    out = multipoles({"Z": wfn.Z, "R": R, "rho": rho, "n_electrons": wfn.n_electrons},
                     grid, table, schedule=compat[1], result=compat[0])
    moment_errors = {}
    for column, suffix in enumerate(("squared", "cubed", "fourth")):
        text = archive.read(
            f"{base}{case}_example/DDEC6/DDEC_atomic_R{suffix}_moments.xyz").decode()
        official = np.array([float(l.split()[4]) for l in text.splitlines()
                             if l.split()[:1] == ["O"]][:3])
        got = np.asarray(out.radial_moments)[:, column]
        moment_errors[suffix] = {"mae": float(np.abs(got-official).mean()),
                                 "max": float(np.abs(got-official).max())}
    records[case] = moment_errors
    print(f"{case:14s} official {official_charges[0]:.6f}  compat {q[True][0]:.6f} "
          f"(max {np.abs(q[True] - official_charges).max():.1e})"
          f"  paper {q[False][0]:.6f} (max {np.abs(q[False] - official_charges).max():.1e})",
          flush=True)
    print("  radial moments", moment_errors, flush=True)
target = Path(__file__).resolve().parent / "results" / "ozone_radial_moments.json"
target.write_text(
    json.dumps(records, indent=1))
