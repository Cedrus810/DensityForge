#!/usr/bin/env python3
"""Compare Chargemol-compatible and exact-QP monotonic reshaping on five DDEC6 cases."""

import argparse
import json
import math
from pathlib import Path
import shutil

from validate_cpp_ddec6_cases import CASES, read_charges, run, write_cube, write_job_control


WATER_CASE = {
    "atoms": [(8, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 0.0)), (1, (0.0, 0.0, 0.0))],
    "periodic": True,
    "net_charge": 0.0,
    "core_electrons": [2, 0, 0],
}


def max_abs_difference(left, right):
    if len(left) != len(right):
        return math.inf
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def matrix_max_abs_difference(left, right):
    if len(left) != len(right):
        return math.inf
    maximum = 0.0
    for left_row, right_row in zip(left, right):
        maximum = max(maximum, max_abs_difference(left_row, right_row))
    return maximum


def charges(result):
    return [atom["charge"] for atom in result["atoms"]]


def mode_summary(result, expected):
    result_charges = charges(result)
    diagnostics = result["diagnostics"]
    return {
        "charges": result_charges,
        "oracle_max_abs_error": max_abs_difference(result_charges, expected),
        "reference_charges_stage1": result["reference_charges_stage1"],
        "reference_charges_stage2": result["reference_charges_stage2"],
        "trace_count": len(result["stage_traces"]),
        "kappa_updates": int(diagnostics["kappa_updates"]),
        "completed_steps": int(diagnostics["completed_steps"]),
        "converged": bool(diagnostics["converged"]),
        "charge_sum": diagnostics["charge_sum"],
        "integrated_electrons": result["integrated_electrons"],
        "final_profile_max_abs": max(
            (abs(value) for profile in result["final_profiles"] for value in profile),
            default=0.0,
        ),
        "radial_density_max_abs": max(
            (abs(value) for profile in result["radial_density"] for value in profile),
            default=0.0,
        ),
    }


def run_cpp(executable, density_path, reference, case, mode, output_path):
    command = [
        str(executable),
        "ddec6",
        str(density_path),
        "--ref",
        str(reference),
        "--net-charge",
        str(case["net_charge"]),
        "--reshape",
        mode,
        "--output",
        str(output_path),
    ]
    if "core_electrons" in case:
        command.extend([
            "--valence",
            "--core-electrons",
            ",".join(map(str, case["core_electrons"])),
        ])
    if case["periodic"]:
        command.append("--periodic")
    run(command, output_path.parent)
    return json.loads(output_path.read_text())


def prepare_case(name, case, case_dir, oracle_root, reference):
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    if name == "official_cp2k_water":
        source = (
            oracle_root
            / "chargemol_09_26_2017"
            / "examples_to_run"
            / "CP2K_water_example"
            / "valence_density.cube"
        )
        if not source.is_file():
            raise FileNotFoundError(source)
        density_path = case_dir / "valence_density.cube"
        shutil.copy2(source, density_path)
    else:
        density_name = "valence_density.cube" if "core_electrons" in case else "total_density.cube"
        density_path = case_dir / density_name
        write_cube(density_path, case)
    write_job_control(case_dir / "job_control.txt", case, reference)
    return density_path


def compare_case(name, case, executable, oracle, reference, case_dir):
    density_path = prepare_case(name, case, case_dir, oracle.parent, reference)
    run([str(oracle)], case_dir)
    expected = read_charges(case_dir / "DDEC6_even_tempered_net_atomic_charges.xyz")
    compatible = run_cpp(
        executable, density_path, reference, case, "chargemol",
        case_dir / "compatible.json",
    )
    exact_qp = run_cpp(
        executable, density_path, reference, case, "qp", case_dir / "exact_qp.json"
    )

    compatible_summary = mode_summary(compatible, expected)
    qp_summary = mode_summary(exact_qp, expected)
    common_trace_count = min(
        compatible_summary["trace_count"], qp_summary["trace_count"]
    )
    trace_delta = max(
        (
            max_abs_difference(
                compatible["stage_traces"][i]["charges"],
                exact_qp["stage_traces"][i]["charges"],
            )
            for i in range(common_trace_count)
        ),
        default=0.0,
    )
    delta = {
        "nac_max_abs": max_abs_difference(
            compatible_summary["charges"], qp_summary["charges"]
        ),
        "qref1_max_abs": max_abs_difference(
            compatible_summary["reference_charges_stage1"],
            qp_summary["reference_charges_stage1"],
        ),
        "qref2_max_abs": max_abs_difference(
            compatible_summary["reference_charges_stage2"],
            qp_summary["reference_charges_stage2"],
        ),
        "common_trace_charges_max_abs": trace_delta,
        "final_profiles_max_abs": matrix_max_abs_difference(
            compatible["final_profiles"], exact_qp["final_profiles"]
        ),
        "radial_density_max_abs": matrix_max_abs_difference(
            compatible["radial_density"], exact_qp["radial_density"]
        ),
        "integrated_electrons_abs": abs(
            compatible_summary["integrated_electrons"]
            - qp_summary["integrated_electrons"]
        ),
        "trace_count": qp_summary["trace_count"] - compatible_summary["trace_count"],
        "kappa_updates": qp_summary["kappa_updates"] - compatible_summary["kappa_updates"],
    }
    return {
        "case": name,
        "oracle_charges": expected,
        "compatible": compatible_summary,
        "exact_qp": qp_summary,
        "delta": delta,
    }


def validate_result(name, result, expected_charge):
    for mode in ("compatible", "exact_qp"):
        summary = result[mode]
        if not summary["converged"] or summary["completed_steps"] != 7:
            raise RuntimeError(f"{name}: {mode} did not complete seven stages")
        if abs(summary["charge_sum"] - expected_charge) > 1e-10:
            raise RuntimeError(f"{name}: {mode} charge sum mismatch")
    if result["compatible"]["trace_count"] != result["exact_qp"]["trace_count"]:
        print(
            f"{name}: note trace count differs "
            f"({result['compatible']['trace_count']} vs {result['exact_qp']['trace_count']})"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-root", type=Path,
                        default=Path("/tmp/ddec6_chargemol_3.5_oracle"))
    parser.add_argument("--densityforge", type=Path, default=Path("build/final/densityforge"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("build/validation/reshaping_ab"))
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

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = dict(CASES)
    cases["official_cp2k_water"] = WATER_CASE
    results = []
    for name, case in cases.items():
        result = compare_case(
            name, case, executable, oracle, reference, output_dir / name
        )
        validate_result(name, result, case["net_charge"])
        results.append(result)
        delta = result["delta"]
        print(
            f"{name}: oracle_err compatible={result['compatible']['oracle_max_abs_error']:.9g} "
            f"qp={result['exact_qp']['oracle_max_abs_error']:.9g} "
            f"nac_delta={delta['nac_max_abs']:.9g} "
            f"qref1_delta={delta['qref1_max_abs']:.9g} "
            f"qref2_delta={delta['qref2_max_abs']:.9g} "
            f"profile_delta={delta['final_profiles_max_abs']:.9g} "
            f"traces={result['compatible']['trace_count']}/{result['exact_qp']['trace_count']} "
            f"kappa={result['compatible']['kappa_updates']}/{result['exact_qp']['kappa_updates']}"
        )

    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"output_dir={output_dir}")
    print(f"report={report_path}")
    print("reshaping_ab_regression=PASS")


if __name__ == "__main__":
    main()
