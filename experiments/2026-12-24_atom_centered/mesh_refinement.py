"""Refine the uniform mesh of the Chargemol-equivalent C++ code on a smooth density.

usage: mesh_refinement.py CASE SPACING SHIFT WORKDIR   (SHIFT in units of SPACING)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from shell_emulation import REF, ROOT

CASES = {"hf": ([9, 1], [[0, 0, 0], [0, 0, 1.8]], [9.0, 1.0], 0.0),
         "h3": ([1, 1, 1], [[-0.9, 0, 0], [0.9, 0, 0], [0, 1.2, 0]], [0.8, 0.8, 0.4], 1.0)}
name, h, shift, work = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
Z, R, pops, charge = CASES[name]
n = 2 * int(np.ceil(9.6 / h)) + 1
axis = (np.arange(n) - n // 2 + shift) * h
rho = sum(p * np.einsum("i,j,k->ijk", *(np.exp(-1.2 * (axis - c) ** 2) for c in center))
          for p, center in zip(pops, R))
rho *= sum(pops) / (rho.sum() * h**3)
cube = work / f"{name}_{h}_{shift}.cube"
with cube.open("w") as out:
    out.write("smooth\nz fastest\n%d %.10f %.10f %.10f\n" % (len(Z), axis[0], axis[0], axis[0]))
    for k in range(3):
        out.write("%d %s\n" % (n, " ".join("%.10f" % (h * (k == j)) for j in range(3))))
    for z, c in zip(Z, R):
        out.write("%d 0.0 %.10f %.10f %.10f\n" % (z, *c))
    row = "%.9e " * n + "\n"
    for plane in rho:
        out.write("".join(row % tuple(line) for line in plane))
result = cube.with_suffix(".json")
subprocess.run([ROOT / "build/final/densityforge", "ddec6", cube, "--ref", REF,
                "--net-charge", str(charge), "--output", result], check=True, stdout=subprocess.DEVNULL)
cube.unlink()
data = json.loads(result.read_text())
r = np.sort(np.concatenate([np.unique(np.round(np.sqrt(sum(np.meshgrid(*[(np.arange(-3, 4) + shift) ** 2] * 3))) * h, 9))]))
empty = [k + 1 for k in range(int(3 * h / 0.0945))
         if not np.any((np.ceil(r / 0.094486299 + 1e-10)).astype(int) == k + 1)]
print(name, f"h={h} shift={shift} empty inner shells of atom 1: {empty}", "stages 4-7:",
      " ".join("%.6f" % t["charges"][0] for t in data["stage_traces"][3:]), flush=True)
