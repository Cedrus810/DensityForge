#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORACLE_ROOT="${DENSITYFORGE_ORACLE_ROOT:-/tmp/ddec6_chargemol_3.5_oracle}"
CASE="$ORACLE_ROOT/chargemol_09_26_2017/examples_to_run/CP2K_water_example"
REFERENCE="$ORACLE_ROOT/chargemol_09_26_2017/atomic_densities"
OUTPUT="${1:-/tmp/ddec6_cpp_ddec6_water.json}"

"${DENSITYFORGE_BIN:-$ROOT/build/densityforge}" ddec6 "$CASE/valence_density.cube" \
  --ref "$REFERENCE" \
  --periodic \
  --valence \
  --core-electrons 2,0,0 \
  --output "$OUTPUT"

python3 - "$OUTPUT" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1]))
expected = [-0.757097, 0.378410, 0.378687]
expected_qref1 = [-0.513006, 0.256231, 0.256775]
expected_qref2 = [-0.831591, 0.415430, 0.416161]
charges = [atom["charge"] for atom in result["atoms"]]

assert result["algorithm"] == "ddec6"
assert result["diagnostics"]["converged"] == 1.0
assert result["diagnostics"]["completed_steps"] == 7.0
assert abs(result["diagnostics"]["charge_sum"]) < 1e-10
assert abs(result["diagnostics"]["input_negative_density_integral"] + 1.0093592054345519e-4) < 1e-12
assert result["diagnostics"]["clamped_negative_density_points"] == 115544
assert abs(result["stage_traces"][0]["diagnostics"]["normalization"] - 0.99999152494098587) < 1e-10

max_error = max(abs(a - b) for a, b in zip(charges, expected))
qref1_error = max(abs(a - b) for a, b in zip(result["reference_charges_stage1"], expected_qref1))
qref2_error = max(abs(a - b) for a, b in zip(result["reference_charges_stage2"], expected_qref2))
assert max_error <= 1e-6, max_error
assert qref1_error <= 1e-6, qref1_error
assert qref2_error <= 1e-6, qref2_error

print("cpp_charges=", charges)
print("chargemol_charges=", expected)
print("max_abs_nac_error=", max_error)
print("max_abs_qref1_error=", qref1_error)
print("max_abs_qref2_error=", qref2_error)
print("negative_density_integral=", result["diagnostics"]["input_negative_density_integral"])
print("clamped_negative_density_points=", result["diagnostics"]["clamped_negative_density_points"])
print("stage1_normalization=", result["stage_traces"][0]["diagnostics"]["normalization"])
print("ddec6_regression=PASS")
PY
