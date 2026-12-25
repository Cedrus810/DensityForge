#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="${CHARGEMOL_ARCHIVE:-$ROOT/reference/chargemol_3.5/chargemol_09_26_2017.zip}"
ORACLE_ROOT="${DENSITYFORGE_ORACLE_ROOT:-/tmp/ddec6_chargemol_3.5_oracle}"
BUILD_ROOT="${DENSITYFORGE_BUILD_ROOT:-/tmp/ddec6_chargemol_build}"
EXPECTED_SHA256="3aec3805536d8b1f4b5b2bbbab3a20a1eff3cfa830aca24ad3d39d03eae0a95b"

command -v gfortran >/dev/null
actual_sha256="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
if [[ "$actual_sha256" != "$EXPECTED_SHA256" ]]; then
  echo "SHA256 mismatch: expected $EXPECTED_SHA256, got $actual_sha256" >&2
  exit 1
fi

"$ROOT/scripts/prepare_chargemol_oracle.sh"

python3 - "$ARCHIVE" "$BUILD_ROOT" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import sys

archive = Path(sys.argv[1])
build_root = Path(sys.argv[2])
prefix = "chargemol_09_26_2017/chargemol_FORTRAN_09_26_2017/sourcecode_linux/"
with ZipFile(archive) as zf:
    for name in zf.namelist():
        if name.startswith(prefix) and not name.endswith("/"):
            zf.extract(name, build_root / "source")
source = build_root / "source" / "chargemol_09_26_2017/chargemol_FORTRAN_09_26_2017/sourcecode_linux"
for mode, script in (("serial", "compile_serial.txt"), ("parallel", "compile_parallel.txt")):
    target = build_root / mode
    target.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.f08"):
        (target / path.name).write_bytes(path.read_bytes())
    compile_script = target / script
    text = (source / script).read_text()
    compile_script.write_text(text)
PY

for mode in serial parallel; do
  script="$BUILD_ROOT/$mode/compile_${mode}.txt"
  python3 - "$script" <<'PY'
from pathlib import Path
import subprocess
import sys

path = Path(sys.argv[1])
text = path.read_text().replace("\r\n", "\n").replace("\r", "\n")
static_runtime = subprocess.check_output(
    ["gfortran", "-print-file-name=libgfortran.a"], text=True
).strip()
if static_runtime == "libgfortran.a" or not Path(static_runtime).is_file():
    text = text.replace(" -static-libgfortran", "")
path.write_text(text)
PY
  (
    cd "$BUILD_ROOT/$mode"
    bash "compile_${mode}.txt" > build.log 2>&1
  )
done

SERIAL="$BUILD_ROOT/serial/Chargemol_09_02_2017_linux_serial"
PARALLEL="$BUILD_ROOT/parallel/Chargemol_09_02_2017_linux_parallel"
test -x "$SERIAL"
test -x "$PARALLEL"

CASE="$ORACLE_ROOT/chargemol_09_26_2017/examples_to_run/CP2K_water_example/DDEC6"
(
  cd "$CASE"
  OMP_NUM_THREADS=1 "$SERIAL"
  cp DDEC6_even_tempered_net_atomic_charges.xyz "$BUILD_ROOT/source_serial_charges.xyz"
  OMP_NUM_THREADS=2 "$PARALLEL"
  cp DDEC6_even_tempered_net_atomic_charges.xyz "$BUILD_ROOT/source_parallel_charges.xyz"
)

python3 - "$BUILD_ROOT" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

def charges(path):
    lines = path.read_text().splitlines()
    n = int(lines[0])
    return [(f[0], float(f[4])) for f in (line.split() for line in lines[2:2+n])]

expected = [("O", -0.757097), ("H", 0.378410), ("H", 0.378687)]
serial = charges(root / "source_serial_charges.xyz")
parallel = charges(root / "source_parallel_charges.xyz")
assert serial == parallel == expected, (serial, parallel, expected)
assert abs(sum(q for _, q in serial)) < 1e-12
print("source_serial=", serial)
print("source_parallel=", parallel)
print("source_build_smoke_test=PASS")
PY

sha256sum "$SERIAL" "$PARALLEL"
