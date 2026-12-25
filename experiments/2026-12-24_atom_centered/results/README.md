# Atom-centered engine result index

- `multipoles.json`: B1 dipole/polarizability/grid checks and Chargemol multipole comparison.
- `ozone_radial_moments.json`: B1 radial moments for four official ozone cases.
- `esp_model_ladder.{json,md}`: B2/B3 streaming ESP validation and 12-molecule model ladder.
- `esp_benchmark.md`: B2 density-fit error, runtime, surface-point count and peak RSS.
- `conformations.{json,md}`: B4 ethylene glycol/NMA conformer charges and fixed-charge ESP cost.
- `reference_library_comparison.{json,md}`: B5 Chargemol vs independent generated reference library.
- `training_params.{json,md}`: B6 trained parameters, gradient check, train/holdout metrics and L0* controls.
- `trained_model_ladder.{json,md}`: B6 follow-up evaluation across L0/L1/L2/L2+P, joint-fit controls, per-conformer results and transfer conclusions.

QM inputs and intermediate NPZ files are kept in the run-specific scratch directory, not in this result directory. Reproduction commands are in `docs/specs/atom_centered_engine.md`.
