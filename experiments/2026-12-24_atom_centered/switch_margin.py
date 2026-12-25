"""How close is Chargemol's all-or-nothing switch to flipping, and what does one flip cost?

Prints, for stages 4-6, the electrons removed by the upper tail limit (switch at 1e-10),
then the change of final charges when the lower limit is forced on for one atom at a time.
usage: switch_margin.py WORKDIR NAME...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import jax
import jax.numpy as jnp
import numpy as np

import densityforge.ddec6 as D
from densityforge import DEFAULT, load_reference, make_grid
from densityforge.radial import cap_decay, cap_deficit, floor_decay, safe_log

np.set_printoptions(precision=4, suppress=True, linewidth=200)
grid = make_grid(100, 302)
c = DEFAULT.spherical_weight
for name in sys.argv[2:]:
    data = np.load(Path(sys.argv[1]) / f"{name}.npz")
    table = load_reference("/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities", data["Z"], grid)
    s = D._setup(data["Z"], data["R"], data["rho"], float(data["n_electrons"]), None)
    _, start, upper, lower = D._start(s, table, grid, DEFAULT)

    @jax.jit
    def pieces(stats):
        wavg = (stats.rho_a * (1 + c * stats.p) - stats.p_rho_a) / (1 - (1 - c) * stats.p)
        capped = jax.vmap(cap_decay, (0, 0, None))(wavg, upper, grid.w_rad)
        return (jax.vmap(cap_deficit, (0, 0, None))(wavg, upper, grid.w_rad), capped,
                jax.vmap(floor_decay, (0, 0, None))(capped, lower, grid.w_rad))

    def run(apply_floor, show=False):
        base = start
        for stage in range(4, 8):
            stats, q, _, _ = D._cycle_stats(base, s, grid)
            deficit, capped, raised = pieces(stats)
            if show and stage < 7:
                print(f"  stage {stage} electrons above upper limit:", " ".join("%.0e" % x for x in np.asarray(deficit)))
            base = safe_log(jnp.where(jnp.asarray(apply_floor)[:, None], raised, capped))
        return np.asarray(q)

    n = len(data["Z"])
    print(name, "Z", data["Z"])
    none = run(np.zeros(n, bool), show=True)
    print("  lower limit off for all:", none)
    print("  lower limit on for all: ", run(np.ones(n, bool)))
    for a in range(n):
        if data["Z"][a] > 1:
            print(f"  switched on for atom {a} (Z={data['Z'][a]}) only: max charge change",
                  "%.4f" % np.abs(run(np.arange(n) == a) - none).max(), flush=True)
