#!/usr/bin/env python3
"""Parse si-morse-index JSON lines and write protocol CSV files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "target" / "release" / "si-morse-index"

THREADS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def run_success(surface: str, temperature: float) -> dict:
    import os

    out = subprocess.check_output(
        [
            str(BIN),
            "--surface",
            surface,
            "--temperature",
            str(temperature),
            "--samples",
            "6",
        ],
        env={**os.environ, **THREADS},
        stderr=subprocess.STDOUT,
    )
    for line in out.decode().splitlines():
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"no JSON from {surface} {temperature} K")


def run_proton_failure(temperature: float, samples: int) -> dict:
    import os

    cmd = [
        str(BIN),
        "--surface",
        "proton",
        "--temperature",
        str(temperature),
        "--samples",
        str(samples),
    ]
    walls: list[float] = []
    error = ""
    for _ in range(samples):
        started = time.perf_counter()
        done = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env={**os.environ, **THREADS},
        )
        walls.append(time.perf_counter() - started)
        text = (done.stdout + done.stderr).strip()
        for line in reversed(text.splitlines()):
            if line.startswith("Error:"):
                error = line.removeprefix("Error:").strip()
                break
        if done.returncode == 0:
            raise RuntimeError(f"proton {temperature} K succeeded unexpectedly")
    wall_median = statistics.median(walls)
    wall_iqr = statistics.quantiles(walls, n=4)[2] - statistics.quantiles(walls, n=4)[0]
    return {
        "temperature": temperature,
        "samples": samples,
        "status": "cold_orbit_failure",
        "cold_error": error,
        "reference": 5274.948415518,
        "certified_bar": 6.9e-8,
        "forces": "",
        "wall_median_s": wall_median,
        "wall_iqr_s": wall_iqr,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "build" / "morse-index",
        help="output directory (default: build/morse-index)",
    )
    parser.add_argument("--prefix", default="morse-index-6")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proton_path = args.out_dir / f"{args.prefix}-proton.csv"
    cbe_path = args.out_dir / f"{args.prefix}-cbe.csv"

    proton_fields = [
        "temperature_K",
        "samples",
        "status",
        "ln_kappa",
        "reference",
        "gap",
        "bar",
        "cold_error",
        "log_det",
        "action",
        "morse_negative",
        "morse_zero",
        "sturm_oscillations",
        "sturm_conjugates",
        "sturm_maslov",
        "forces",
        "hvps",
        "det_hvps",
        "wall_median_s",
        "wall_iqr_s",
    ]
    cbe_fields = [
        "temperature_K",
        "samples",
        "status",
        "ln_kappa",
        "reference",
        "gap",
        "bar",
        "morse_negative",
        "morse_zero",
        "sturm_oscillations",
        "sturm_conjugates",
        "sturm_maslov",
        "forces",
        "hvps",
        "det_hvps",
        "wall_median_s",
        "wall_iqr_s",
    ]

    proton_rows = []
    for temperature in (150.0, 100.0, 50.0):
        if temperature == 50.0:
            fail = run_proton_failure(temperature, 6)
            proton_rows.append(
                {
                    "temperature_K": fail["temperature"],
                    "samples": fail["samples"],
                    "status": fail["status"],
                    "ln_kappa": "",
                    "reference": fail["reference"],
                    "gap": "",
                    "bar": fail["certified_bar"],
                    "cold_error": fail["cold_error"],
                    "log_det": "",
                    "action": "",
                    "morse_negative": "",
                    "morse_zero": "",
                    "sturm_oscillations": "",
                    "sturm_conjugates": "",
                    "sturm_maslov": "",
                    "forces": fail["forces"],
                    "hvps": "",
                    "det_hvps": "",
                    "wall_median_s": fail["wall_median_s"],
                    "wall_iqr_s": fail["wall_iqr_s"],
                }
            )
            continue
        row = run_success("proton", temperature)
        proton_rows.append(
            {
                "temperature_K": row["temperature"],
                "samples": row["samples"],
                "status": "certified",
                "ln_kappa": row["ln_kappa"],
                "reference": row["reference"],
                "gap": row["gap"],
                "bar": row["bar"],
                "cold_error": "",
                "log_det": row["log_det"],
                "action": row["action"],
                "morse_negative": row["negative"],
                "morse_zero": row["zero"],
                "sturm_oscillations": row["sturm_oscillations"],
                "sturm_conjugates": row["sturm_conjugates"],
                "sturm_maslov": row["sturm_maslov"],
                "forces": row["forces"],
                "hvps": row["hvps"],
                "det_hvps": row["det_hvps"],
                "wall_median_s": row["wall_median_s"],
                "wall_iqr_s": row["wall_iqr_s"],
            }
        )

    cbe_rows = []
    for temperature in (150.0, 100.0):
        row = run_success("cbe", temperature)
        cbe_rows.append(
            {
                "temperature_K": row["temperature"],
                "samples": row["samples"],
                "status": "certified",
                "ln_kappa": row["ln_kappa"],
                "reference": row["reference"],
                "gap": row["gap"],
                "bar": row["bar"],
                "morse_negative": row["negative"],
                "morse_zero": row["zero"],
                "sturm_oscillations": row["sturm_oscillations"],
                "sturm_conjugates": row["sturm_conjugates"],
                "sturm_maslov": row["sturm_maslov"],
                "forces": row["forces"],
                "hvps": row["hvps"],
                "det_hvps": row["det_hvps"],
                "wall_median_s": row["wall_median_s"],
                "wall_iqr_s": row["wall_iqr_s"],
            }
        )

    with proton_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=proton_fields)
        writer.writeheader()
        writer.writerows(proton_rows)

    with cbe_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cbe_fields)
        writer.writeheader()
        writer.writerows(cbe_rows)

    print(f"proton_sha256={sha256_file(proton_path)}")
    print(f"cbe_sha256={sha256_file(cbe_path)}")


if __name__ == "__main__":
    main()