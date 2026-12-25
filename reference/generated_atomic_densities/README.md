# Independent atomic reference densities

Generated on 2026-12-25 with `experiments/2026-12-24_atom_centered/reference_library.py`.

- Method: PySCF B3LYP/aug-cc-pVTZ atomic and atomic-ion SCF.
- Spherical average: 266-point Lebedev quadrature (order 27).
- Radial grid: 500 pm cutoff, 100 shells.
- Elements and charge states: H(-1..+1), C(-1..+4), N(-1..+4), O(-1..+3), F(-1..+2), S(-1..+4), Cl(-1..+3).
- Anion policy: only q = -1 is generated. More negative ions are omitted rather than represented by unbound diffuse SCF solutions.
- `metadata.json` records SCF energies when available and the shell-integration residual for every profile. Cached profiles resumed after an interrupted run have `energy: null`.
- The DensityForge loader applies the same monotone envelope and electron-count normalization used for compatibility profiles. Raw generated densities are not claimed to be exact radial integrals.

Regenerate (PySCF environment):

```bash
python experiments/2026-12-24_atom_centered/reference_library.py generate reference/generated_atomic_densities
```

These files are independently generated from open basis-set definitions and PySCF calculations; they do not contain Chargemol source or reference data. Basis-set and PySCF license notices should accompany any redistribution.
