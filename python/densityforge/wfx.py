"""Minimal AIM-WFX reader/writer and density evaluation (Cartesian GTOs, no ECP)."""
import re
from typing import NamedTuple

import numpy as np

# Exponents of the WFX primitive types 1..35 (s, p, d, f, g).
_TYPES = np.array([
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1),
    (3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1), (0, 2, 1),
    (1, 2, 0), (1, 0, 2), (0, 1, 2), (1, 1, 1),
    (4, 0, 0), (0, 4, 0), (0, 0, 4), (3, 1, 0), (3, 0, 1), (1, 3, 0), (0, 3, 1),
    (1, 0, 3), (0, 1, 3), (2, 2, 0), (2, 0, 2), (0, 2, 2), (2, 1, 1), (1, 2, 1), (1, 1, 2)])


class Wavefunction(NamedTuple):
    Z: np.ndarray
    R: np.ndarray
    charge: float
    centre: np.ndarray    # primitive -> atom
    power: np.ndarray     # (n_prim, 3)
    exponent: np.ndarray
    coefficient: np.ndarray  # (n_mo, n_prim)
    occupation: np.ndarray
    spin: list

    @property
    def n_electrons(self):
        return float(self.Z.sum() - self.charge)


def _numbers(text):
    return np.array(re.sub(r"[dD]([+-])", r"E\1", text).split(), float)


def read_wfx(text):
    def section(name):
        return re.search(f"<{re.escape(name)}>(.*?)</{re.escape(name)}>", text, re.S).group(1)

    if int(_numbers(section("Number of Core Electrons"))[0]) != 0:
        raise ValueError("WFX files with an effective core potential are not supported")
    kinds = _numbers(section("Primitive Types")).astype(int)
    if kinds.max() > len(_TYPES):
        raise ValueError(f"unsupported primitive type {kinds.max()}")
    occupation = _numbers(section("Molecular Orbital Occupation Numbers"))
    orbitals = re.sub(r"<MO Number>.*?</MO Number>", " ",
                      section("Molecular Orbital Primitive Coefficients"), flags=re.S)
    return Wavefunction(
        Z=_numbers(section("Atomic Numbers")).astype(int),
        R=_numbers(section("Nuclear Cartesian Coordinates")).reshape(-1, 3),
        charge=float(_numbers(section("Net Charge"))[0]),
        centre=_numbers(section("Primitive Centers")).astype(int) - 1,
        power=_TYPES[kinds - 1],
        exponent=_numbers(section("Primitive Exponents")),
        coefficient=_numbers(orbitals).reshape(len(occupation), -1),
        occupation=occupation,
        spin=[line.strip() for line in
              section("Molecular Orbital Spin Types").strip().splitlines()])


def density(wfn, points, block=4096):
    points = np.asarray(points)
    flat = points.reshape(-1, 3)
    rho = np.empty(len(flat))
    centres = wfn.R[wfn.centre]
    for start in range(0, len(flat), block):
        d = flat[start:start + block, None, :] - centres
        prim = np.exp(-wfn.exponent * np.einsum("gpx,gpx->gp", d, d))
        for axis in range(3):
            for power in range(1, wfn.power.max() + 1):
                mask = wfn.power[:, axis] >= power
                prim[:, mask] *= d[:, mask, axis]
        mo = prim @ wfn.coefficient.T
        rho[start:start + block] = (mo * mo) @ wfn.occupation
    return rho.reshape(points.shape[:-1])


def write_wfx(wfn, title="densityforge"):
    n_alpha = sum(n / 2 if s == "Alpha and Beta" else n * (s == "Alpha")
                  for n, s in zip(wfn.occupation, wfn.spin))
    n_beta = wfn.occupation.sum() - n_alpha

    def rows(values, fmt, per_line):
        text = [fmt % v for v in np.ravel(values)]
        return "\n".join(" ".join(text[i:i + per_line]) for i in range(0, len(text), per_line))

    kinds = [int(np.flatnonzero((_TYPES == p).all(axis=1))[0]) + 1 for p in wfn.power]
    orbitals = "\n".join(f"<MO Number>\n{i + 1}\n</MO Number>\n{rows(c, '%.14E', 4)}"
                         for i, c in enumerate(wfn.coefficient))
    n_mo = len(wfn.occupation)
    sections = [
        ("Title", title), ("Keywords", "GTO"), ("Number of Nuclei", len(wfn.Z)),
        ("Number of Occupied Molecular Orbitals", n_mo), ("Number of Perturbations", 0),
        ("Net Charge", int(round(wfn.charge))),
        ("Number of Electrons", int(round(wfn.n_electrons))),
        ("Number of Alpha Electrons", int(round(n_alpha))),
        ("Number of Beta Electrons", int(round(n_beta))),
        ("Electronic Spin Multiplicity", int(round(n_alpha - n_beta)) + 1),
        ("Number of Core Electrons", 0),
        ("Nuclear Names", "\n".join(f"X{i + 1}" for i in range(len(wfn.Z)))),
        ("Atomic Numbers", rows(wfn.Z, "%d", 1)),
        ("Nuclear Charges", rows(wfn.Z, "%.14E", 1)),
        ("Nuclear Cartesian Coordinates", rows(wfn.R, "%.14E", 3)),
        ("Number of Primitives", len(kinds)),
        ("Primitive Centers", rows(wfn.centre + 1, "%d", 20)),
        ("Primitive Types", rows(kinds, "%d", 20)),
        ("Primitive Exponents", rows(wfn.exponent, "%.14E", 5)),
        ("Molecular Orbital Occupation Numbers", rows(wfn.occupation, "%.14E", 1)),
        ("Molecular Orbital Energies", rows(np.zeros(n_mo), "%.14E", 1)),
        ("Molecular Orbital Spin Types", "\n".join(wfn.spin)),
        ("Molecular Orbital Primitive Coefficients", orbitals),
    ]
    return "".join(f"<{name}>\n{body}\n</{name}>\n" for name, body in sections)
