#!/usr/bin/env python3
"""Compare DensityForge WFX density generation with official Chargemol ozone results."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import zipfile


CASES = {
    "ozone_cation": {
        "wfx": "GAUSSIAN_WFX_ozone+1_PW91_example/ozone+1_PW91.wfx",
        "expected": "GAUSSIAN_WFX_ozone+1_PW91_example/DDEC6/DDEC6_even_tempered_net_atomic_charges.xyz",
        "net_charge": 1.0,
    },
    "ozone_singlet": {
        "wfx": "GAUSSIAN_WFX_ozone_singlet_PW91_example/ozone_singlet_PW91.wfx",
        "expected": "GAUSSIAN_WFX_ozone_singlet_PW91_example/DDEC6/DDEC6_even_tempered_net_atomic_charges.xyz",
        "net_charge": 0.0,
    },
}


def read_expected_charges(text):
    charges = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0] == "O":
            charges.append(float(fields[4]))
    if len(charges) != 3:
        raise RuntimeError("failed to parse official ozone NAC file")
    return charges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densityforge", type=Path, default=Path("build/final/densityforge"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--archive", type=Path,
                        default=Path("reference/chargemol_3.5/chargemol_09_26_2017.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/validation/wfx_ozone"))
    parser.add_argument("--spacing", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=5e-3)
    args = parser.parse_args()

    executable = args.densityforge.resolve()
    reference = args.reference.resolve()
    archive = args.archive.resolve()
    if not executable.is_file():
        parser.error(f"DensityForge executable not found: {executable}")
    if not reference.is_dir():
        parser.error(f"reference directory not found: {reference}")
    if not archive.is_file():
        parser.error(f"Chargemol archive not found: {archive}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "chargemol_09_26_2017/examples_to_run/"
    results = []
    with zipfile.ZipFile(archive) as source:
        for name, case in CASES.items():
            case_dir = output_dir / name
            case_dir.mkdir(parents=True, exist_ok=True)
            wfx_path = case_dir / Path(case["wfx"]).name
            wfx_path.write_bytes(source.read(prefix + case["wfx"]))
            expected = read_expected_charges(source.read(prefix + case["expected"]).decode())
            output_path = case_dir / "cpp.json"
            command = [
                str(executable),
                "ddec6",
                str(wfx_path),
                "--ref",
                str(reference),
                "--grid-spacing",
                str(args.spacing),
                "--grid-padding",
                "6",
                "--threads",
                str(args.threads),
                "--output",
                str(output_path),
            ]
            result = subprocess.run(
                command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise RuntimeError(f"command failed: {' '.join(command)}\n{result.stdout}")
            data = json.loads(output_path.read_text())
            actual = [atom["charge"] for atom in data["atoms"]]
            max_error = max(abs(a - b) for a, b in zip(actual, expected))
            if data["diagnostics"]["converged"] != 1.0:
                raise RuntimeError(f"{name}: DDEC6 did not complete seven stages")
            if abs(data["diagnostics"]["charge_sum"] - case["net_charge"]) > 1e-10:
                raise RuntimeError(f"{name}: charge sum mismatch")
            if abs(data["integrated_electrons"] - (24.0 if name == "ozone_singlet" else 23.0)) > 0.01:
                raise RuntimeError(f"{name}: density integral mismatch")
            if abs(actual[1] - actual[2]) > 1e-8:
                raise RuntimeError(f"{name}: equivalent oxygen symmetry broken")
            if max_error > args.tolerance:
                raise RuntimeError(f"{name}: max NAC error {max_error:.9g} > {args.tolerance:.9g}")
            results.append({
                "case": name,
                "expected_charges": expected,
                "actual_charges": actual,
                "max_abs_error": max_error,
                "integrated_electrons": data["integrated_electrons"],
                "trace_count": len(data["stage_traces"]),
            })
            print(
                f"{name}: cpp={actual} oracle={expected} "
                f"max_abs_error={max_error:.9g} integral={data['integrated_electrons']:.9g}"
            )

    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"output_dir={output_dir}")
    print("wfx_ozone_regression=PASS")


if __name__ == "__main__":
    main()
