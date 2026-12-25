"""Chargemol's shells and end-point limits on a uniform mesh of the accurate density.

usage: mesh_emulation.py CASE SPACING [OFFSET]   (OFFSET: mesh shift in units of SPACING)
Electrons lost by point-sampling the cores are returned to the mesh point nearest each
nucleus, where the partition fraction of that atom is ~1.
The mesh must hit a nucleus-centred point in shell 1 (use OFFSET 0 for ozone).
"""
import sys
import zipfile

import jax.numpy as jnp
import numpy as np

from shell_emulation import REF, ROOT
from densityforge.quadrature import BOHR_PER_PM, atom_points, make_grid
from densityforge.radial import cap_decay, floor_decay
from densityforge.reference import _ion_shells
from densityforge.wfx import density, read_wfx

case, h = sys.argv[1], float(sys.argv[2])
offset = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
archive = zipfile.ZipFile(ROOT / "reference/chargemol_3.5/chargemol_09_26_2017.zip")
base = "chargemol_09_26_2017/examples_to_run/GAUSSIAN_WFX_ozone"
wfn = read_wfx(archive.read(f"{base}{case}_example/ozone{case}.wfx").decode())
N, n_shell, pad = len(wfn.Z), 100, 7.0
dr = 500 * BOHR_PER_PM / n_shell
axes = [(np.arange(np.floor((wfn.R[:, k].min() - pad) / h), np.ceil((wfn.R[:, k].max() + pad) / h)) + offset) * h
        for k in range(3)]
points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
rho = density(wfn, points)
sampled = rho.sum() * h**3
d = [np.linalg.norm(points - c, axis=1) for c in wfn.R]
index = [np.maximum(np.ceil(x / dr + 1e-10).astype(int) - 1, 0) for x in d]
keep = [np.flatnonzero(i < n_shell) for i in index]
index = [i[k] for i, k in zip(index, keep)]
# Accurate minus sampled electrons under a smooth window around each nucleus.
g = make_grid(400, 302)
accurate = density(wfn, np.asarray(atom_points(jnp.asarray(wfn.R), g)))
window = lambda x: np.exp(-(x / 0.5) ** 2)
missing = [np.asarray(g.w_rad) @ (window(np.asarray(g.r)) * (accurate[a] @ np.asarray(g.w_ang))) / h**3
           - window(d[a]) @ rho for a in range(N)]
for a in range(N):
    rho[np.argmin(d[a])] += missing[a]
corrected = rho.sum() * h**3
count = np.stack([np.bincount(i, minlength=n_shell) for i in index])
volume = count * h**3


def stats(w):
    W = np.zeros(len(rho))
    for a in range(N):
        W[keep[a]] += w[a][index[a]]
    out = []
    for a in range(N):
        Wa = W[keep[a]]
        p = w[a][index[a]] / Wa
        ra = p * rho[keep[a]]
        out.append([np.bincount(index[a], f, n_shell) / np.maximum(count[a], 1)
                    for f in (ra, p * ra, p, np.sqrt(Wa), 1 / np.sqrt(Wa))])
    return np.moveaxis(np.array(out), 1, 0)


def charge(rho_a):
    n = (rho_a * volume).sum(1)
    return wfn.Z - n * wfn.n_electrons / n.sum()


table = {z: _ion_shells(REF, z, 500, n_shell) for z in set(wfn.Z.tolist())}
ion = lambda q: np.stack([(np.floor(q[a]) + 1 - q[a]) * table[z][int(np.floor(q[a]))]
                          + (q[a] - np.floor(q[a])) * table[z][int(np.floor(q[a])) + 1]
                          for a, z in enumerate(wfn.Z)])
solve = lambda f, x, lim: np.stack([np.asarray(f(*map(jnp.asarray, z))) for z in zip(x, lim, volume)])
q, line = np.zeros(N), []
for k in (1, 2):
    stock, local = charge(stats(ion(q))[0]), charge(stats(ion(q) ** 4)[0])
    q = (2 * local + stock) / 3
    line += [f"stock{k}={stock[0]:.6f}", f"local{k}={local[0]:.6f}"]
y = stats(ion(q))[0]
y *= ((wfn.Z - q) / (y * volume).sum(1))[:, None]
w = solve(cap_decay, y, np.ones_like(y))
s = stats(w)
tau = np.where(count > 0, w * s[4] / np.where(count > 0, s[3], 1), 1.0)
buried = np.maximum(1 - tau**2, 1e-12)
for stage in range(4, 8):
    s = stats(w)
    line.append(f"st{stage}={charge(s[0])[0]:.6f}")
    wavg = (s[0] * (1 + 0.2 * s[2]) - s[1]) / (1 - 0.8 * s[2])
    w = solve(floor_decay, solve(cap_decay, wavg, np.exp(-1.75 * buried * dr)), np.exp(-2.5 / buried * dr))
print(case, f"h={h} offset={offset} sampled={sampled:.5f} corrected={corrected:.5f}", " ".join(line), flush=True)
