#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec "$ROOT/build/cuda/densityforge" ddec6 \
  /tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/examples_to_run/CP2K_water_example/valence_density.cube \
  --ref /tmp/ddec6_chargemol_3.5_oracle/chargemol_09_26_2017/atomic_densities \
  --periodic --valence --core-electrons 2,0,0 \
  --backend cuda --output /tmp/ddec6_cuda_profile_water.json
