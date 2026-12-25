"""QM half of the molecule benchmark (PySCF environment, no JAX execution).

usage: molecules_qm.py WORKDIR NAME...
B3LYP/def2-SVP at the MMFF geometries of geometries.json; writes WORKDIR/NAME.npz and NAME.wfx.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
import numpy as np
import pyscf

from densityforge import pyscf_adapter as adapter
from densityforge.quadrature import make_grid
from densityforge.wfx import write_wfx

work, names = Path(sys.argv[1]), sys.argv[2:]
work.mkdir(parents=True, exist_ok=True)
geometries = json.loads((HERE / "geometries.json").read_text())
for name in names:
    entry = geometries[name]
    mol = pyscf.M(atom=entry["atoms"], basis="def2-svp", charge=entry["charge"], verbose=0)
    mf = mol.RKS(xc="b3lyp")
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{name}: SCF not converged")
    np.savez(work / f"{name}.npz", **adapter.sample(mf, make_grid(100, 302)))
    (work / f"{name}.wfx").write_text(write_wfx(adapter.to_wavefunction(mf), name))
    print(time.strftime("%H:%M:%S"), name, "E =", mf.e_tot, flush=True)
