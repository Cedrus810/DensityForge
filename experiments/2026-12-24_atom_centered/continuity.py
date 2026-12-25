"""Charge along a bond stretch: atom-centred engine against the uniform-mesh C++ code.

Two smooth Gaussian atoms (F, H) so that both codes integrate the density accurately.
Roughness = RMS deviation of the scan from its own cubic fit.
usage: continuity.py WORKDIR
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from shell_emulation import REF, ROOT
import jax.numpy as jnp
from densityforge import atom_points, find_schedule, load_reference, make_grid

work = Path(sys.argv[1])
Z, pops, alpha = np.array([9, 1]), (9.0, 1.0), 1.2
bond = np.linspace(1.70, 1.90, 41)
grid = make_grid(100, 302)
table = load_reference(REF, Z, grid)


def engine(d, compat):
    R = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, d]])
    points = atom_points(R, grid)
    rho = sum(n * (alpha / np.pi) ** 1.5 * jnp.exp(-alpha * jnp.sum((points - c) ** 2, -1))
              for n, c in zip(pops, R))
    return float(find_schedule(Z, R, rho, grid, table, 10.0, chargemol_compat=compat)[0].charges[1])


def mesh(d, h=0.18):
    n = 2 * int(np.ceil(9.6 / h)) + 1
    axis = (np.arange(n) - n // 2) * h
    g = lambda c: np.exp(-alpha * (axis - c) ** 2)
    rho = np.einsum("i,j,k->ijk", g(0), g(0), pops[0] * g(0) + pops[1] * g(d))
    rho *= 10.0 / (rho.sum() * h**3)
    cube = work / f"scan_{d:.4f}.cube"
    row = "%.9e " * n + "\n"
    with cube.open("w") as out:
        out.write("scan\nz fastest\n2 %.10f %.10f %.10f\n" % (axis[0], axis[0], axis[0]))
        for k in range(3):
            out.write("%d %s\n" % (n, " ".join("%.10f" % (h * (k == j)) for j in range(3))))
        out.write("9 0 0 0 0\n1 0 0 0 %.10f\n" % d)
        for plane in rho:
            out.write("".join(row % tuple(line) for line in plane))
    subprocess.run([ROOT / "build/final/densityforge", "ddec6", cube, "--ref", REF, "--net-charge", "0",
                    "--output", cube.with_suffix(".json")], check=True, stdout=subprocess.DEVNULL)
    cube.unlink()
    return json.loads(cube.with_suffix(".json").read_text())["atoms"][1]["charge"]


curves = {"atom-centred, paper": [engine(d, False) for d in bond],
          "atom-centred, compat": [engine(d, True) for d in bond]}
with ThreadPoolExecutor(8) as pool:
    curves["uniform mesh 0.18 (C++)"] = list(pool.map(mesh, bond))
for name, q in curves.items():
    q = np.array(q)
    fit = np.polynomial.Polynomial.fit(bond, q, 3)(bond)
    print(f"{name:26s} q(H) {q[0]:.6f} -> {q[-1]:.6f}  roughness {np.sqrt(np.mean((q - fit) ** 2)):.1e}"
          f"  largest step deviation {np.abs(np.diff(q - fit)).max():.1e}", flush=True)
(Path(__file__).parent / "results").mkdir(exist_ok=True)
(Path(__file__).parent / "results/continuity.json").write_text(
    json.dumps({"bond": bond.tolist(), **curves}))
