"""shell_emulation on a benchmark molecule, one line per variant.  usage: shell_molecule.py WORKDIR NAME"""
import json
import sys
from pathlib import Path

import numpy as np

from shell_emulation import shell_ddec6
from densityforge.wfx import density, read_wfx

np.set_printoptions(precision=4, suppress=True, linewidth=200)
work, name = Path(sys.argv[1]), sys.argv[2]
wfn = read_wfx((work / f"{name}.wfx").read_text())
official = np.array(json.loads((Path(__file__).parent / f"results/{name}.json").read_text())["chargemol"])
cache = {}


def rho(wfn, points):
    if "rho" not in cache:
        cache["rho"] = density(wfn, points)
    return cache["rho"]


print(name, "Z", wfn.Z, "\n  Chargemol              ", official)
for limits in (False, True):
    for skip in (False, True):
        t = shell_ddec6(wfn, average_limits=limits, skip_floor=skip, order=23, n_sub=2, density=rho)
        q = t["stage7"]
        print(f"  {'mean    ' if limits else 'endpoint'} skip_floor={skip!s:5}", q, "max diff %.4f" % np.abs(q - official).max(),
              "skipped", [t[f"skipped{k}"].astype(int).tolist() for k in (4, 5, 6)] if skip else "", flush=True)
