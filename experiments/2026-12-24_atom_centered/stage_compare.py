"""Stage-by-stage charges of the engine next to a finished Chargemol run (molecules_compare.py)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import jax.numpy as jnp
import numpy as np

import densityforge.ddec6 as D
from densityforge import DEFAULT, load_reference, make_grid

np.set_printoptions(precision=4, suppress=True, linewidth=200)
work, name = Path(sys.argv[1]), sys.argv[2]
data = np.load(work / f"{name}.npz")
grid = make_grid(100, 302)
table = load_reference("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities", data["Z"], grid)
s = D._setup(data["Z"], data["R"], data["rho"], float(data["n_electrons"]), None)
history, base, upper, lower = D._start(s, table, grid, DEFAULT)
ours = {"stock1": history[0][0], "ref1": history[0][1], "stock2": history[1][0], "ref2": history[1][1]}
for stage in range(4, 8):
    stats, q, _, _ = D._cycle_stats(base, s, grid)
    ours[f"stage{stage}"] = q
    base = D._tail_update_jit(stats, upper, lower, grid, DEFAULT, chargemol_compat=True)
log = next((work / name).glob("*.output")).read_text()
number = r"[-+]?\d+\.\d+"


def blocks(title):
    return [np.array(re.findall(number, m), float)
            for m in re.findall(re.escape(title) + r"[^\n]*\n((?:\s*" + number + r"[^\n]*\n)+)", log)]


net, ref = blocks("Net atomic charges for the current iteration"), blocks("The updated reference ion charges will be")
official = dict(zip(["stock1", "stock2", "stage4", "stage5", "stage6", "stage7"], net)) | \
    dict(zip(["ref1", "ref2"], ref))
print(name, "Z", data["Z"], "Chargemol cycles", len(net))
for key, q in ours.items():
    print(f"{key:7s} ours", np.asarray(q), f"\n        cm  ", official[key], " max diff %.4f" % np.abs(np.asarray(q) - official[key]).max())
print([l for l in log.splitlines() if re.search("ncore =|nvalence =|raw number|spacing|totnum|Iterations", l)][:9])
