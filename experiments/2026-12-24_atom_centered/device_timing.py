"""Value / jvp / vjp timing of the engine on the default JAX device.

usage: device_timing.py WORKDIR NAME...   (npz files from molecules_qm.py)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import jax
import jax.numpy as jnp
import numpy as np

from densityforge import load_reference, make_grid, partition
from densityforge.response import charges

REF = "/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities"
grid = make_grid(100, 302)
print(jax.__version__, jax.devices(), flush=True)
for name in sys.argv[2:]:
    data = np.load(Path(sys.argv[1]) / f"{name}.npz")
    Z, R, rho, ne = data["Z"], jnp.asarray(data["R"]), jnp.asarray(data["rho"]), float(data["n_electrons"])
    table = load_reference(REF, Z, grid)
    result, schedule = charges(data, grid, table)
    f = lambda rho, R, grid, table: partition(Z, R, rho, grid, table, ne, schedule=schedule).charges
    runs = {"value": jax.jit(f),
            "jvp": jax.jit(lambda a, b, g, t: jax.jvp(lambda x, y: f(x, y, g, t), (a, b), (a, b))[1]),
            "vjp": jax.jit(jax.grad(lambda a, b, g, t: f(a, b, g, t)[0], (0, 1)))}
    text = []
    for key, run in runs.items():
        start = time.time()
        jax.block_until_ready(run(rho, R, grid, table))
        compiled = time.time() - start
        times = []
        for _ in range(5):
            start = time.time()
            jax.block_until_ready(run(rho, R, grid, table))
            times.append(time.time() - start)
        text.append(f"{key} {np.median(times) * 1e3:.0f} ms (compile {compiled:.1f} s)")
    print(f"{name} N={len(Z)} q0={float(result.charges[0]):.12f}", "; ".join(text), flush=True)
