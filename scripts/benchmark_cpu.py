#!/usr/bin/env python3
"""Benchmark DensityForge DDEC6 on representative CUBE, WFX, and VASP inputs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import zipfile

from validate_cpp_ddec6_cases import CASES, write_cube


def run_timed(command, timing_path):
    start = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        try:
            os.execvp(str(command[0]), [str(value) for value in command])
        finally:
            os._exit(127)
    _, status, usage = os.wait4(pid, 0)
    elapsed = time.perf_counter() - start
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, command))}")
    rss = int(usage.ru_maxrss)
    timing_path.write_text(f"{elapsed:.9f} {rss}\n")
    return elapsed, rss


def median(values):
    return statistics.median(values) if values else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densityforge", type=Path, default=Path("build/final/densityforge"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--oracle-root", type=Path,
                        default=Path("/tmp/ddec6_chargemol_3.5_oracle"))
    parser.add_argument("--archive", type=Path,
                        default=Path("reference/chargemol_3.5/chargemol_09_26_2017.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("build/validation/cpu_benchmark"))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--case", choices=("water_cube", "hf_cube", "vasp_nacl", "wfx_ozone"))
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    executable = args.densityforge.resolve()
    reference = args.reference.resolve()
    oracle_root = args.oracle_root.resolve()
    archive = args.archive.resolve()
    if not executable.is_file():
        parser.error(f"DensityForge executable not found: {executable}")
    if not reference.is_dir():
        parser.error(f"reference directory not found: {reference}")
    if not archive.is_file():
        parser.error(f"Chargemol archive not found: {archive}")
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    water_dir = output_dir / "water"
    water_dir.mkdir()
    water_cube = water_dir / "valence_density.cube"
    shutil.copy2(
        oracle_root / "chargemol_09_26_2017/examples_to_run/CP2K_water_example/valence_density.cube",
        water_cube,
    )

    hf_dir = output_dir / "hf"
    hf_dir.mkdir()
    hf_cube = hf_dir / "total_density.cube"
    write_cube(hf_cube, CASES["neutral_hf"])

    vasp_dir = output_dir / "vasp_nacl"
    vasp_dir.mkdir()
    wfx_dir = output_dir / "wfx_ozone"
    wfx_dir.mkdir()
    prefix = "chargemol_09_26_2017/examples_to_run/"
    with zipfile.ZipFile(archive) as source:
        for filename in ("CHGCAR", "AECCAR0", "AECCAR2", "POTCAR"):
            (vasp_dir / filename).write_bytes(
                source.read(prefix + "VASP5_NaCl_bulk_example/" + filename)
            )
        (wfx_dir / "ozone.wfx").write_bytes(
            source.read(prefix + "GAUSSIAN_WFX_ozone+1_PW91_example/ozone+1_PW91.wfx")
        )

    cases = {
        "water_cube": [
            executable, "ddec6", water_cube, "--ref", reference,
            "--periodic", "--valence", "--core-electrons", "2,0,0",
            "--backend", args.backend,
        ],
        "hf_cube": [
            executable, "ddec6", hf_cube, "--ref", reference, "--net-charge", "0",
            "--backend", args.backend,
        ],
        "vasp_nacl": [
            executable, "ddec6", vasp_dir, "--ref", reference,
            "--backend", args.backend,
        ],
        "wfx_ozone": [
            executable, "ddec6", wfx_dir / "ozone.wfx", "--ref", reference,
            "--grid-spacing", "0.1", "--grid-padding", "6", "--threads", str(args.threads),
            "--backend", args.backend,
        ],
    }

    summary = {}
    for name, base_command in cases.items():
        if args.case is not None and name != args.case:
            continue
        records = []
        for repeat in range(args.repeat):
            case_dir = output_dir / name
            case_dir.mkdir(exist_ok=True)
            output_path = case_dir / f"result_{repeat}.json"
            timing_path = case_dir / f"time_{repeat}.txt"
            command = [*base_command, "--output", output_path]
            elapsed, rss = run_timed(command, timing_path)
            data = json.loads(output_path.read_text())
            diagnostics = data["diagnostics"]
            records.append({
                "wall_seconds": elapsed,
                "max_rss_kb": rss,
                "geometry_seconds": diagnostics["geometry_seconds"],
                "stage1_2_seconds": diagnostics["stage1_2_seconds"],
                "conditioning_seconds": diagnostics["conditioning_seconds"],
                "iteration_seconds": diagnostics["iteration_seconds"],
                "total_seconds": diagnostics["total_seconds"],
                "trace_count": len(data["stage_traces"]),
                "kappa_updates": int(diagnostics["kappa_updates"]),
            })
        aggregate = {
            key: median([record[key] for record in records])
            for key in (
                "wall_seconds", "max_rss_kb", "geometry_seconds", "stage1_2_seconds",
                "conditioning_seconds", "iteration_seconds", "total_seconds",
            )
        }
        aggregate["trace_count"] = records[0]["trace_count"]
        aggregate["kappa_updates"] = records[0]["kappa_updates"]
        aggregate["runs"] = records
        summary[name] = aggregate
        print(
            f"{name}: wall={aggregate['wall_seconds']:.3f}s "
            f"rss={aggregate['max_rss_kb'] / 1024:.1f}MiB "
            f"geometry={aggregate['geometry_seconds']:.3f}s "
            f"stage1_2={aggregate['stage1_2_seconds']:.3f}s "
            f"conditioning={aggregate['conditioning_seconds']:.3f}s "
            f"iterations={aggregate['iteration_seconds']:.3f}s"
        )

    report_path = output_dir / "summary.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"output_dir={output_dir}")
    print("cpu_benchmark=PASS")


if __name__ == "__main__":
    main()
