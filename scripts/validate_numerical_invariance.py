#!/usr/bin/env python3
"""Run DensityForge periodic and numerical-invariance regression cases."""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess


NACL_CELL = 8.0
NACL_ATOMS = [
    (11, (2.0, 2.0, 2.0), 1.0),
    (17, (6.0, 6.0, 6.0), 7.0),
]
HF_ATOMS = [
    (9, (0.0, 0.0, 0.0), 9.0),
    (1, (0.0, 0.0, 1.8), 1.0),
]


def write_cube(path, atoms, shape, spacing, origin, values):
    with path.open("w") as output:
        output.write("DensityForge numerical-invariance fixture\n")
        output.write("OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n")
        output.write(
            f"{len(atoms):5d} {origin[0]: .12f} {origin[1]: .12f} {origin[2]: .12f}\n"
        )
        for axis, count in enumerate(shape):
            vector = [0.0, 0.0, 0.0]
            vector[axis] = spacing
            output.write(f"{count:5d} {vector[0]: .12f} {vector[1]: .12f} {vector[2]: .12f}\n")
        for atomic_number, position in atoms:
            output.write(
                f"{atomic_number:5d} 0.0 {position[0]: .12f} "
                f"{position[1]: .12f} {position[2]: .12f}\n"
            )
        nx, ny, nz = shape
        for i in range(nx):
            for j in range(ny):
                start = (i * ny + j) * nz
                output.write(" ".join(f"{value:.12e}" for value in values[start:start + nz]) + "\n")


def periodic_density(point, cell, atoms, decay, image_range=1):
    value = 0.0
    for _, center, population in atoms:
        for i in range(-image_range, image_range + 1):
            for j in range(-image_range, image_range + 1):
                for k in range(-image_range, image_range + 1):
                    r2 = (
                        (point[0] - center[0] - i * cell) ** 2
                        + (point[1] - center[1] - j * cell) ** 2
                        + (point[2] - center[2] - k * cell) ** 2
                    )
                    value += population * math.exp(-decay * r2)
    return value


def periodic_base_values(cell, spacing, origin, atoms, decay):
    n = int(round(cell / spacing))
    values = []
    for i in range(n):
        x = origin[0] + i * spacing
        for j in range(n):
            y = origin[1] + j * spacing
            for k in range(n):
                z = origin[2] + k * spacing
                values.append(periodic_density((x, y, z), cell, atoms, decay))
    target = sum(atom[2] for atom in atoms)
    scale = target / (sum(values) * spacing ** 3)
    return n, [value * scale for value in values]


def write_periodic_case(path, reps, spacing, origin_shift=(0.0, 0.0, 0.0), decay=1.2):
    base_n, base = periodic_base_values(
        NACL_CELL, spacing, origin_shift, NACL_ATOMS, decay
    )
    n = base_n * reps
    atoms = []
    for i in range(reps):
        for j in range(reps):
            for k in range(reps):
                for atomic_number, center, _ in NACL_ATOMS:
                    atoms.append(
                        (
                            atomic_number,
                            (
                                center[0] + i * NACL_CELL,
                                center[1] + j * NACL_CELL,
                                center[2] + k * NACL_CELL,
                            ),
                        )
                    )
    values = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                values.append(base[(i % base_n) * base_n * base_n + (j % base_n) * base_n + (k % base_n)])
    write_cube(path, atoms, (n, n, n), spacing, origin_shift, values)
    return atoms


def molecular_values(box, spacing, atoms, decay):
    n = int(round(box / spacing))
    origin = (-box / 2.0, -box / 2.0, -box / 2.0)
    values = []
    for i in range(n):
        x = origin[0] + i * spacing
        for j in range(n):
            y = origin[1] + j * spacing
            for k in range(n):
                z = origin[2] + k * spacing
                value = 0.0
                for _, center, population in atoms:
                    r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2
                    value += population * math.exp(-decay * r2)
                values.append(value)
    target = sum(atom[2] for atom in atoms)
    scale = target / (sum(values) * spacing ** 3)
    return n, origin, [value * scale for value in values]


def write_molecular_case(path, box, spacing, decay=1.2):
    n, origin, values = molecular_values(box, spacing, HF_ATOMS, decay)
    atoms = [(atomic_number, center) for atomic_number, center, _ in HF_ATOMS]
    write_cube(path, atoms, (n, n, n), spacing, origin, values)
    return atoms


def run_case(executable, reference, cube_path, output_path, atoms, periodic, valence):
    command = [
        str(executable),
        "ddec6",
        str(cube_path),
        "--ref",
        str(reference),
        "--reshape",
        "chargemol",
        "--output",
        str(output_path),
    ]
    if periodic:
        command.append("--periodic")
    if valence:
        command.extend(["--valence", "--core-electrons", ",".join(["10"] * len(atoms))])
    result = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if result.returncode:
        raise RuntimeError(f"command failed: {' '.join(command)}\n{result.stdout}")
    return json.loads(output_path.read_text())


def charges(result):
    return [atom["charge"] for atom in result["atoms"]]


def validate_common(result, expected_charge=0.0):
    diagnostics = result["diagnostics"]
    if diagnostics["converged"] != 1.0 or diagnostics["completed_steps"] != 7.0:
        raise RuntimeError("DDEC6 did not complete seven stages")
    if abs(diagnostics["charge_sum"] - expected_charge) > 1e-10:
        raise RuntimeError("DDEC6 charge sum mismatch")
    if not all(math.isfinite(value) for value in charges(result)):
        raise RuntimeError("non-finite DDEC6 charge")


def max_species_difference(reference_result, repeated_result):
    reference_charges = charges(reference_result)
    repeated_charges = charges(repeated_result)
    maximum = 0.0
    for index, atomic_number in enumerate(atom["Z"] for atom in repeated_result["atoms"]):
        reference_index = next(
            i for i, atom in enumerate(reference_result["atoms"]) if atom["Z"] == atomic_number
        )
        maximum = max(maximum, abs(repeated_charges[index] - reference_charges[reference_index]))
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densityforge", type=Path, default=Path("build/final/densityforge"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("build/validation/numerical_invariance"))
    parser.add_argument("--supercell-tolerance", type=float, default=1e-10)
    parser.add_argument("--origin-tolerance", type=float, default=5e-4)
    parser.add_argument("--refinement-tolerance", type=float, default=2e-3)
    parser.add_argument("--vacuum-tolerance", type=float, default=5e-4)
    args = parser.parse_args()

    executable = args.densityforge.resolve()
    reference = args.reference.resolve()
    if not executable.is_file():
        parser.error(f"DensityForge executable not found: {executable}")
    if not reference.is_dir():
        parser.error(f"reference directory not found: {reference}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    summary = {}

    periodic_dir = output_dir / "periodic"
    periodic_dir.mkdir()
    periodic_results = {}
    for reps in (1, 2):
        case_dir = periodic_dir / f"nac_{reps}x{reps}x{reps}"
        case_dir.mkdir()
        cube = case_dir / "valence_density.cube"
        atoms = write_periodic_case(cube, reps, 0.5)
        result = run_case(executable, reference, cube, case_dir / "result.json", atoms, True, True)
        validate_common(result)
        periodic_results[reps] = result
    supercell_delta = max_species_difference(periodic_results[1], periodic_results[2])
    if supercell_delta > args.supercell_tolerance:
        raise RuntimeError(f"supercell invariance failed: {supercell_delta:.9g}")
    summary["supercell_max_charge_delta"] = supercell_delta
    print(f"nac_supercell_max_charge_delta={supercell_delta:.9g}")

    origin_dir = output_dir / "origin_shift"
    origin_dir.mkdir()
    cube = origin_dir / "valence_density.cube"
    atoms = write_periodic_case(cube, 1, 0.5, (0.25, 0.25, 0.25))
    shifted = run_case(executable, reference, cube, origin_dir / "result.json", atoms, True, True)
    validate_common(shifted)
    origin_delta = max_species_difference(periodic_results[1], shifted)
    if origin_delta > args.origin_tolerance:
        raise RuntimeError(f"origin-shift invariance failed: {origin_delta:.9g}")
    summary["origin_shift_max_charge_delta"] = origin_delta
    print(f"nac_origin_shift_max_charge_delta={origin_delta:.9g}")

    refinement_dir = output_dir / "refinement"
    refinement_dir.mkdir()
    refinement_results = {}
    for spacing in (0.5, 0.25, 0.125):
        case_dir = refinement_dir / f"spacing_{spacing}"
        case_dir.mkdir()
        cube = case_dir / "valence_density.cube"
        atoms = write_periodic_case(cube, 1, spacing)
        result = run_case(executable, reference, cube, case_dir / "result.json", atoms, True, True)
        validate_common(result)
        refinement_results[spacing] = result
    refinement_deltas = {
        "0.5_to_0.25": max_species_difference(refinement_results[0.5], refinement_results[0.25]),
        "0.25_to_0.125": max_species_difference(refinement_results[0.25], refinement_results[0.125]),
    }
    if max(refinement_deltas.values()) > args.refinement_tolerance:
        raise RuntimeError(f"grid refinement failed: {refinement_deltas}")
    summary["refinement_max_charge_deltas"] = refinement_deltas
    print(f"nac_refinement_deltas={refinement_deltas}")

    vacuum_dir = output_dir / "vacuum"
    vacuum_dir.mkdir()
    vacuum_results = {}
    for box in (16.0, 24.0, 32.0):
        case_dir = vacuum_dir / f"box_{box:g}"
        case_dir.mkdir()
        cube = case_dir / "total_density.cube"
        atoms = write_molecular_case(cube, box, 0.5)
        result = run_case(executable, reference, cube, case_dir / "result.json", atoms, False, False)
        validate_common(result)
        vacuum_results[box] = result
    vacuum_deltas = {
        "16_to_24": max_species_difference(vacuum_results[16.0], vacuum_results[24.0]),
        "24_to_32": max_species_difference(vacuum_results[24.0], vacuum_results[32.0]),
    }
    if max(vacuum_deltas.values()) > args.vacuum_tolerance:
        raise RuntimeError(f"vacuum invariance failed: {vacuum_deltas}")
    summary["vacuum_max_charge_deltas"] = vacuum_deltas
    print(f"hf_vacuum_deltas={vacuum_deltas}")

    tail_dir = output_dir / "low_density_tail"
    tail_dir.mkdir()
    cube = tail_dir / "total_density.cube"
    atoms = write_molecular_case(cube, 32.0, 0.5, decay=0.05)
    tail = run_case(executable, reference, cube, tail_dir / "result.json", atoms, False, False)
    validate_common(tail)
    summary["low_density_tail"] = {
        "charges": charges(tail),
        "uncovered_density_integral": tail["diagnostics"].get("uncovered_density_integral"),
        "integrated_electrons": tail["integrated_electrons"],
    }
    print(f"low_density_tail_charges={charges(tail)}")

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"output_dir={output_dir}")
    print("numerical_invariance_regression=PASS")


if __name__ == "__main__":
    main()
