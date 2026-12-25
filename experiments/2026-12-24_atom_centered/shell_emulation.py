"""Reproduce Chargemol's radial discretisation on accurate atom-centred quadrature.

Piecewise-constant w_A on uniform shells and decay limits taken at the shell itself,
as in Chargemol; shell averages integrated accurately instead of on a uniform mesh.
Separates "radial discretisation" from "integration mesh" in the difference to Chargemol.
"""
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import jax.numpy as jnp
from scipy.integrate import lebedev_rule

from densityforge.quadrature import BOHR_PER_PM
from densityforge.radial import cap_decay, floor_decay
from densityforge.reference import _ion_shells
from densityforge.wfx import density, read_wfx

REF = os.environ.get("DENSITYFORGE_REFERENCE",
                     "/tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities")


def shell_ddec6(wfn, average_limits=False, n_shell=100, n_sub=4, order=47, skip_floor=False, density=density):
    """skip_floor: leave out the lower limit (Eqs. 85-92) for atoms whose upper limit is inactive."""
    rcut = 500 * BOHR_PER_PM
    dr = rcut / n_shell
    node, weight = np.polynomial.legendre.leggauss(n_sub)
    r = ((np.arange(n_shell)[:, None] + 0.5 * (node + 1)) * dr).ravel()
    w_r = 4 * np.pi * r**2 * np.tile(0.5 * dr * weight, n_shell)
    omega, w_a = lebedev_rule(order)
    omega, w_a = omega.T, w_a / w_a.sum()
    N = len(wfn.Z)
    points = wfn.R[:, None, None] + r[None, :, None, None] * omega
    rho = density(wfn, points)
    own = np.repeat(np.arange(n_shell), n_sub)
    d = np.linalg.norm(points[:, None] - wfn.R[None, :, None, None], axis=-1)
    index = np.ceil(d / dr + 1e-10).astype(int) - 1
    for a in range(N):
        index[a, a] = own[:, None]
    inside = index < n_shell
    index = np.minimum(index, n_shell - 1)
    volume = np.bincount(own, w_r)

    def stats(w):
        W = sum(np.where(inside[:, a], w[a][index[:, a]], 0.0) for a in range(N))
        p = w[:, own, None] / W
        average = lambda f: np.stack([np.bincount(own, w_r * (f[a] @ w_a)) / volume for a in range(N)])
        return average(p * rho), average(p * p * rho), average(p), average(np.sqrt(W)), average(1 / np.sqrt(W))

    tables = {z: _ion_shells(REF, z, 500, n_shell) for z in set(wfn.Z.tolist())}

    def ion(q):
        rows = []
        for charge, z in zip(q, wfn.Z):
            table, lo = tables[z], int(np.floor(charge))
            if charge >= max(table):  # beyond the library: scale by electron count
                rows.append(table[max(table)] * (z - charge) / (z - max(table)))
            else:
                rows.append((lo + 1 - charge) * table[lo] + (charge - lo) * table[lo + 1])
        return np.stack(rows)

    def charge(rho_a):
        n = rho_a @ volume
        return wfn.Z - n * wfn.n_electrons / n.sum()

    q, trace = np.zeros(N), {}
    for k in (1, 2):
        stock, local = charge(stats(ion(q))[0]), charge(stats(ion(q) ** 4)[0])
        q = (2 * local + stock) / 3
        trace[f"qref{k}"] = q
        trace.setdefault("hirshfeld", stock)
    y = stats(ion(q))[0]
    y *= ((wfn.Z - q) / (y @ volume))[:, None]
    solve = lambda f, x, lim: np.stack([np.asarray(f(jnp.asarray(a), jnp.asarray(b), jnp.asarray(volume)))
                                        for a, b in zip(x, lim)])
    w = solve(cap_decay, y, np.ones_like(y))
    _, _, _, root, inverse = stats(w)
    buried = np.maximum(1 - (w * inverse / root) ** 2, 1e-12)
    low, high = 1.75 * buried, 2.5 / buried
    if average_limits:
        mean = lambda h: np.concatenate([h[:, :1], 0.5 * (h[:, 1:] + h[:, :-1])], axis=1)
        low, high = mean(low), mean(high)
    for stage in range(4, 8):
        rho_a, p_rho, p, _, _ = stats(w)
        trace[f"stage{stage}"] = charge(rho_a)
        wavg = (rho_a * (1 + 0.2 * p) - p_rho) / (1 - 0.8 * p)
        capped = solve(cap_decay, wavg, np.exp(-low * dr))
        w = solve(floor_decay, capped, np.exp(-high * dr))
        if skip_floor:
            inactive = np.abs(capped - wavg).max(axis=1) <= 1e-12 * wavg.max(axis=1)
            w = np.where(inactive[:, None], capped, w)
            trace[f"skipped{stage}"] = inactive
    return trace


if __name__ == "__main__":
    archive = zipfile.ZipFile(ROOT / "reference/chargemol_3.5/chargemol_09_26_2017.zip")
    base = "chargemol_09_26_2017/examples_to_run/GAUSSIAN_WFX_ozone"
    for case in sys.argv[1:] or ("+1_PW91", "_singlet_PW91", "_triplet_PW91", "_triplet_CCSD"):
        wfn = read_wfx(archive.read(f"{base}{case}_example/ozone{case}.wfx").decode())
        lines = archive.read(f"{base}{case}_example/DDEC6/DDEC6_even_tempered_net_atomic_charges.xyz")
        official = [float(l.split()[4]) for l in lines.decode().splitlines() if l.split()[:1] == ["O"]][0]
        for average_limits, skip_floor in ((False, False), (False, True)):
            trace = shell_ddec6(wfn, average_limits, skip_floor=skip_floor)
            skipped = "".join(str(int(trace.pop(f"skipped{k}", np.zeros(3))[a])) for k in (4, 5, 6) for a in (0, 1))
            print(case, f"skip_floor={skip_floor!s:5}", " ".join(f"{k}={v[0]:.6f}" for k, v in trace.items()),
                  f"official={official:.6f} skipped(atom1,atom2 per stage)={skipped}", flush=True)
