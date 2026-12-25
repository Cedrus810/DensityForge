"""Engine half of the molecule benchmark: atom-centred DDEC6 against Chargemol 3.5.

usage: molecules_compare.py WORKDIR NAME...      (after molecules_qm.py)
Both use the same wavefunction; Chargemol builds its own 0.14 bohr mesh from the WFX.
Chargemol charges already in results/NAME.json are reused.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
import numpy as np

from densityforge import load_reference, make_grid
from densityforge.response import charges

ORACLE = Path("/tmp/ddec6_chargemol_3.5_oracle")
REF = ORACLE / "chargemol_09_26_2017/atomic_densities"
work, names = Path(sys.argv[1]), sys.argv[2:]
geometries = json.loads((HERE / "geometries.json").read_text())
(HERE / "results").mkdir(exist_ok=True)
grid = make_grid(100, 302)


def log(*items):
    print(time.strftime("%H:%M:%S"), *items, flush=True)


def chargemol(name, charge):
    folder = work / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(work / f"{name}.wfx", folder)
    (folder / "job_control.txt").write_text(
        f"<net charge>\n{charge:.1f}\n</net charge>\n\n"
        "<periodicity along A, B, and C vectors>\n.false.\n.false.\n.false.\n"
        "</periodicity along A, B, and C vectors>\n\n"
        f"<atomic densities directory complete path>\n{REF}/\n</atomic densities directory complete path>\n\n"
        f"<input filename>\n{name}.wfx\n</input filename>\n\n"
        "<charge type>\nDDEC6\n</charge type>\n\n<compute BOs>\n.false.\n</compute BOs>\n")
    with (folder / "run.log").open("w") as out:
        subprocess.run([ORACLE / "Chargemol_09_26_2017_linux_parallel"], cwd=folder, stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    lines = (folder / "DDEC6_even_tempered_net_atomic_charges.xyz").read_text().splitlines()
    return [float(l.split()[4]) for l in lines[2:2 + int(lines[0])]]


for name in names:
    target = HERE / "results" / f"{name}.json"
    previous = json.loads(target.read_text()) if target.exists() else {}
    entry, data = geometries[name], np.load(work / f"{name}.npz")
    table = load_reference(REF, data["Z"], grid)
    record = {"symbols": [a[0] for a in entry["atoms"]], "net_charge": entry["charge"]}
    for key in ("paper", "compat"):
        start = time.time()
        result, schedule = charges(data, grid, table, chargemol_compat=key == "compat")
        record[key] = np.asarray(result.charges).tolist()
        record[key + "_kappa_cycles"] = sum(schedule)
        record[key + "_seconds"] = time.time() - start
        record["normalization_minus_1"] = float(result.normalization) - 1
    if "chargemol" in previous:
        record |= {k: previous[k] for k in ("chargemol", "chargemol_seconds")}
    else:
        start = time.time()
        record["chargemol"] = chargemol(name, entry["charge"])
        record["chargemol_seconds"] = time.time() - start
    target.write_text(json.dumps(record, indent=1))
    for key in ("compat", "paper"):
        error = np.abs(np.array(record[key]) - record["chargemol"])
        log(name, key, f"MAE {error.mean():.1e} max {error.max():.1e}")
