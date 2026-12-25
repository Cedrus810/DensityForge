#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="${CHARGEMOL_ARCHIVE:-$ROOT/reference/chargemol_3.5/chargemol_09_26_2017.zip}"
ORACLE_ROOT="${DENSITYFORGE_ORACLE_ROOT:-/tmp/ddec6_chargemol_3.5_oracle}"
URL="https://sourceforge.net/projects/ddec/files/chargemol_09_26_2017.zip/download"
EXPECTED_SHA256="3aec3805536d8b1f4b5b2bbbab3a20a1eff3cfa830aca24ad3d39d03eae0a95b"

mkdir -p "$(dirname "$ARCHIVE")" "$ORACLE_ROOT"

if [[ ! -f "$ARCHIVE" ]]; then
  curl -fL --retry 3 --connect-timeout 20 -o "$ARCHIVE" "$URL"
fi

actual_sha256="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
if [[ "$actual_sha256" != "$EXPECTED_SHA256" ]]; then
  echo "SHA256 mismatch: expected $EXPECTED_SHA256, got $actual_sha256" >&2
  exit 1
fi

python3 - "$ARCHIVE" "$ORACLE_ROOT" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import shutil
import sys

archive = Path(sys.argv[1])
root = Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
prefixes = (
    "chargemol_09_26_2017/atomic_densities/",
    "chargemol_09_26_2017/examples_to_run/CP2K_water_example/",
    "chargemol_09_26_2017/chargemol_FORTRAN_09_26_2017/compiled_binaries/linux/",
)
with ZipFile(archive) as zf:
    for name in zf.namelist():
        if name.startswith(prefixes):
            zf.extract(name, root)

source = root / "chargemol_09_26_2017"
case = source / "examples_to_run/CP2K_water_example/DDEC6"
case.mkdir(parents=True, exist_ok=True)
shutil.copy2(source / "examples_to_run/CP2K_water_example/valence_density.cube", case / "valence_density.cube")

control = case / "job_control.txt"
text = control.read_text()
text = text.replace("/home/tamanz/bin/atomic_densities/", str(source / "atomic_densities") + "/")
text = text.replace("<input filename>\nCP2K_water_example\n", "<input filename>\nvalence_density.cube\n")
control.write_text(text)

for name in ("Chargemol_09_26_2017_linux_serial", "Chargemol_09_26_2017_linux_parallel"):
    binary = root / name
    shutil.copy2(source / "chargemol_FORTRAN_09_26_2017/compiled_binaries/linux" / name, binary)
    binary.chmod(0o755)

print(f"oracle_root={root}")
print(f"case={case}")
print(f"atomic_density_files={sum(1 for p in (source / 'atomic_densities').iterdir() if p.is_file())}")
PY

cd "$ORACLE_ROOT/chargemol_09_26_2017/examples_to_run/CP2K_water_example/DDEC6"
OMP_NUM_THREADS=1 "$ORACLE_ROOT/Chargemol_09_26_2017_linux_serial"
cp DDEC6_even_tempered_net_atomic_charges.xyz "$ORACLE_ROOT/serial_charges.xyz"
OMP_NUM_THREADS=2 "$ORACLE_ROOT/Chargemol_09_26_2017_linux_parallel"
cp DDEC6_even_tempered_net_atomic_charges.xyz "$ORACLE_ROOT/parallel_charges.xyz"

python3 - "$ORACLE_ROOT" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

def charges(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    return [(f[0], float(f[4])) for f in (line.split() for line in lines[2:2+n])]

serial = charges(root / "serial_charges.xyz")
parallel = charges(root / "parallel_charges.xyz")
expected = [("O", -0.757097), ("H", 0.378410), ("H", 0.378687)]
assert serial == expected, (serial, expected)
assert parallel == expected, (parallel, expected)
assert abs(sum(q for _, q in serial)) < 1e-12
print("serial_charges=", serial)
print("parallel_charges=", parallel)
print("smoke_test=PASS")
PY
