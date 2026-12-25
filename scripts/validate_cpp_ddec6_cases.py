#!/usr/bin/env python3
"""Compare the C++ DDEC6 implementation with Chargemol on synthetic CUBE inputs."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


CASES = {
    "neutral_hf": {
        "atoms": [(9, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 1.8))],
        "populations": [9.0, 1.0],
        "shape": (108, 108, 108),
        "spacing": 0.18,
        "origin": (-9.63, -9.63, -9.63),
        "periodic": False,
        "net_charge": 0.0,
    },
    "cation_h3": {
        "atoms": [(1, (-0.9, 0.0, 0.0)), (1, (0.9, 0.0, 0.0)), (1, (0.0, 1.2, 0.0))],
        "populations": [0.8, 0.8, 0.4],
        "shape": (108, 108, 108),
        "spacing": 0.18,
        "origin": (-9.63, -9.63, -9.63),
        "periodic": False,
        "net_charge": 1.0,
    },
    "periodic_nacl": {
        "atoms": [(11, (3.0, 3.0, 3.0)), (17, (9.0, 9.0, 9.0))],
        "populations": [1.0, 7.0],
        "shape": (64, 64, 64),
        "spacing": 0.1875,
        "origin": (0.0, 0.0, 0.0),
        "periodic": True,
        "net_charge": 0.0,
        "core_electrons": [10, 10],
    },
    "cation_na2_kappa": {
        "atoms": [(11, (-1.5, 0.0, 0.0)), (11, (1.5, 0.0, 0.0))],
        "populations": [0.99, 0.01],
        "shape": (108, 108, 108),
        "spacing": 0.18,
        "origin": (-9.63, -9.63, -9.63),
        "periodic": False,
        "net_charge": 1.0,
        "core_electrons": [10, 10],
        "expected_kappa_updates": 10,
        "expected_trace_count": 17,
    },
}


def write_cube(path, case):
    nx, ny, nz = case["shape"]
    spacing = case["spacing"]
    origin = case["origin"]
    volume = spacing ** 3
    atoms = case["atoms"]
    populations = case["populations"]
    values = []
    for i in range(nx):
        x = origin[0] + i * spacing
        for j in range(ny):
            y = origin[1] + j * spacing
            for k in range(nz):
                z = origin[2] + k * spacing
                density = 0.0
                for (_, center), population in zip(atoms, populations):
                    r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2
                    density += population * math.exp(-1.2 * r2)
                values.append(density)
    target = sum(populations)
    scale = target / (sum(values) * volume)
    values = [value * scale for value in values]

    with path.open("w") as output:
        output.write("DensityForge synthetic Gaussian density\n")
        output.write("OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n")
        output.write(f"{len(atoms):5d} {origin[0]: .12f} {origin[1]: .12f} {origin[2]: .12f}\n")
        for axis, count in enumerate(case["shape"]):
            vector = [0.0, 0.0, 0.0]
            vector[axis] = spacing
            output.write(f"{count:5d} {vector[0]: .12f} {vector[1]: .12f} {vector[2]: .12f}\n")
        for atomic_number, center in atoms:
            output.write(f"{atomic_number:5d} 0.0 {center[0]: .12f} {center[1]: .12f} {center[2]: .12f}\n")
        for i in range(nx):
            for j in range(ny):
                start = (i * ny + j) * nz
                row = values[start:start + nz]
                output.write(" ".join(f"{value:.12e}" for value in row) + "\n")
    return target


def write_job_control(path, case, reference):
    flags = ".true." if case["periodic"] else ".false."
    path.write_text(
        "<periodicity along A, B, and C vectors>\n"
        f"{flags}\n{flags}\n{flags}\n"
        "</periodicity along A, B, and C vectors>\n\n"
        "<net charge>\n"
        f"{case['net_charge']:.1f}\n"
        "</net charge>\n\n"
        "<atomic densities directory complete path>\n"
        f"{reference}/\n"
        "</atomic densities directory complete path>\n\n"
        f"<input filename>\n{'valence_density.cube' if 'core_electrons' in case else 'total_density.cube'}\n</input filename>\n"
    )
    if "core_electrons" in case:
        with path.open("a") as output:
            output.write("\n<number of core electrons>\n")
            for (atomic_number, _), core in zip(case["atoms"], case["core_electrons"]):
                output.write(f"{atomic_number} {core}\n")
            output.write("</number of core electrons>\n")


def read_charges(path):
    lines = path.read_text().splitlines()
    count = int(lines[0])
    return [float(fields[4]) for fields in (line.split() for line in lines[2:2 + count])]


def run(command, cwd):
    environment = dict(os.environ, OMP_NUM_THREADS="1")
    result = subprocess.run(command, cwd=cwd, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(map(str, command))}\n{result.stdout}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-root", type=Path,
                        default=Path("/tmp/ddec6_chargemol_3.5_oracle"))
    parser.add_argument("--densityforge", type=Path, default=Path("build/densityforge"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    oracle_root = args.oracle_root.resolve()
    source = oracle_root / "chargemol_09_26_2017"
    reference = source / "atomic_densities"
    oracle = oracle_root / "Chargemol_09_26_2017_linux_serial"
    executable = args.densityforge.resolve()
    if not reference.is_dir() or not oracle.is_file():
        parser.error("Chargemol oracle is not prepared; run scripts/prepare_chargemol_oracle.sh first")
    if not executable.is_file():
        parser.error(f"DensityForge executable not found: {executable}")

    temporary = None
    if args.output_dir is None:
        temporary = tempfile.TemporaryDirectory(prefix="densityforge_ddec6_cases_")
        output_dir = Path(temporary.name)
    else:
        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for name, case in CASES.items():
        case_dir = output_dir / name
        if case_dir.exists():
            shutil.rmtree(case_dir)
        case_dir.mkdir(parents=True)
        density_name = "valence_density.cube" if "core_electrons" in case else "total_density.cube"
        density_path = case_dir / density_name
        target = write_cube(density_path, case)
        write_job_control(case_dir / "job_control.txt", case, reference)
        run([str(oracle)], case_dir)
        expected = read_charges(case_dir / "DDEC6_even_tempered_net_atomic_charges.xyz")

        command = [str(executable), "ddec6", str(density_path),
                   "--ref", str(reference), "--net-charge", str(case["net_charge"]),
                   "--output", str(case_dir / "cpp.json")]
        if "core_electrons" in case:
            command.extend(["--valence", "--core-electrons",
                            ",".join(map(str, case["core_electrons"]))])
        if case["periodic"]:
            command.append("--periodic")
        run(command, case_dir)
        result = json.loads((case_dir / "cpp.json").read_text())
        actual = [atom["charge"] for atom in result["atoms"]]
        errors = [abs(a - b) for a, b in zip(actual, expected)]
        max_error = max(errors)
        print(f"{name}: cpp={actual} oracle={expected} max_abs_error={max_error:.9g}")
        if result["diagnostics"]["converged"] != 1.0:
            failures.append(f"{name}: C++ did not complete seven stages")
        if result["diagnostics"]["completed_steps"] != 7.0:
            failures.append(f"{name}: C++ completed_steps != 7")
        if abs(sum(actual) - case["net_charge"]) > 1e-10:
            failures.append(f"{name}: C++ charge sum mismatch")
        reconstructed = target + sum(case.get("core_electrons", []))
        normalization_tolerance = 1e-6 if "core_electrons" in case else 1e-8
        if abs(result["integrated_electrons"] - reconstructed) > normalization_tolerance:
            failures.append(f"{name}: synthetic density normalization mismatch")
        if max_error > args.tolerance:
            failures.append(f"{name}: max error {max_error:.9g} > {args.tolerance:.9g}")
        kappa_updates = sum(trace["diagnostics"].get("update_kappa") == 1.0
                            for trace in result["stage_traces"])
        if "expected_kappa_updates" in case and kappa_updates != case["expected_kappa_updates"]:
            failures.append(f"{name}: kappa updates {kappa_updates} != {case['expected_kappa_updates']}")
        if "expected_trace_count" in case and len(result["stage_traces"]) != case["expected_trace_count"]:
            failures.append(f"{name}: trace count {len(result['stage_traces'])} != {case['expected_trace_count']}")
        if min(result["atoms"][i]["population"] for i in range(len(actual))) < -args.tolerance:
            failures.append(f"{name}: negative final valence population")

    print(f"output_dir={output_dir}")
    if failures:
        raise SystemExit("\n".join(failures))
    print("synthetic_ddec6_regression=PASS")


if __name__ == "__main__":
    main()
