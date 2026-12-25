#!/usr/bin/env python3
"""Compare DensityForge VASP NaCl handling with official Chargemol results."""

import argparse
import json
from pathlib import Path
import subprocess
import zipfile


CASES = {
    "vasp4_nacl": "VASP4_NaCl_bulk_example",
    "vasp5_nacl": "VASP5_NaCl_bulk_example",
}


def read_expected_charges(text):
    charges = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0] in {"Na", "Cl"}:
            charges.append(float(fields[4]))
    if len(charges) != 2:
        raise RuntimeError("failed to parse official NaCl NAC file")
    return charges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densityforge", type=Path, default=Path("build/final/densityforge"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--archive", type=Path,
                        default=Path("reference/chargemol_3.5/chargemol_09_26_2017.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/validation/vasp_nacl"))
    parser.add_argument("--tolerance", type=float, default=5e-4)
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
            for filename in ("CHGCAR", "AECCAR0", "AECCAR2", "POTCAR"):
                (case_dir / filename).write_bytes(source.read(prefix + case + "/" + filename))
            expected = read_expected_charges(
                source.read(prefix + case + "/DDEC6/DDEC6_even_tempered_net_atomic_charges.xyz").decode()
            )
            output_path = case_dir / "cpp.json"
            command = [
                str(executable),
                "ddec6",
                str(case_dir),
                "--ref",
                str(reference),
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
            if abs(data["diagnostics"]["charge_sum"]) > 1e-10:
                raise RuntimeError(f"{name}: charge sum mismatch")
            if abs(data["integrated_electrons"] - 28.0) > 0.05:
                raise RuntimeError(f"{name}: density integral mismatch")
            if abs(actual[0] + actual[1]) > 1e-8:
                raise RuntimeError(f"{name}: NaCl symmetry broken")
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
    print("vasp_nacl_regression=PASS")


if __name__ == "__main__":
    main()
