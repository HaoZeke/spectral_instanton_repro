"""Serial head-to-head of `si-gpridge-cpmd --rate` builds.

Each sample is one process pinned to core 0 with one thread. A row keeps
ln kappa, its bar, forces, HVPs and the wall time the binary reports. A
build whose `forces` also count the orbit HVPs (the base host and
chirp-cos-1 count a Jacobian product as a gradient call) is named with
`--inclusive`; its pure forces are `forces - orbit_hvps` from the profile
line, and are left unset where the binary prints no profile. The
force-equivalent is `forces + jet_cost * hvps`, with `jet_cost` the measured
cost of one directional jet in forces on the surface.
"""

import argparse
import json
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
THREADS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}


def proton_inputs(directory):
    """The coupled well's saddle at the origin and its minima at (∓5, 5)."""
    directory.mkdir(parents=True, exist_ok=True)
    saddle = directory / "proton-saddle.f64"
    minima = directory / "proton-minima.f64"
    saddle.write_bytes(struct.pack("2d", 0.0, 0.0))
    minima.write_bytes(struct.pack("4d", -5.0, 5.0, 5.0, 5.0))
    return saddle, minima


def command(binary, surface, temperature, files):
    args = ["taskset", "-c", "0", str(binary), "--rate", "--surface", surface, "--temperature", str(temperature)]
    if surface == "cbe":
        saddle = ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "cbe_saddle_x.f64"
        args += ["--saddle", str(saddle), "--minima", str(saddle), "--pes", str(files["cbe_library"])]
    else:
        args += ["--saddle", str(files["proton_saddle"]), "--minima", str(files["proton_minima"])]
    return args


def run_once(binary, surface, temperature, files, timeout):
    started = time.perf_counter()
    try:
        done = subprocess.run(
            command(binary, surface, temperature, files),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **THREADS},
        )
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout} s", "elapsed_s": time.perf_counter() - started}
    elapsed = time.perf_counter() - started
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if done.returncode != 0 or not lines:
        tail = [line for line in done.stderr.splitlines() if line.strip()]
        return {"error": tail[-2] if len(tail) >= 2 else done.stderr.strip(), "elapsed_s": elapsed}
    row = json.loads(lines[0])
    for line in lines[1:]:
        extra = json.loads(line)
        if "profile" in extra:
            row["profile"] = extra
    row["elapsed_s"] = elapsed
    return row


def ln_kappa(row):
    if "ln_kappa" in row:
        return row["ln_kappa"]
    return row["ln_qts_ratio"]


def summarise(rows, inclusive, jet_cost):
    good = [r for r in rows if "error" not in r]
    if not good:
        return {"error": rows[0]["error"], "samples": len(rows)}
    first = good[0]
    forces = first["forces"]
    pure = forces
    if inclusive:
        profile = first.get("profile")
        pure = forces - profile["orbit_hvps"] if profile is not None else None
    out = {
        "samples": len(good),
        "failed": len(rows) - len(good),
        "ln_kappa": ln_kappa(first),
        "bar": first["bar"],
        "forces_reported": forces,
        "forces": pure,
        "hvps": first["hvps"],
        "force_equivalents": None if pure is None else pure + jet_cost * first["hvps"],
        "wall_median_s": statistics.median(r["wall_s"] for r in good),
        "wall_s": [r["wall_s"] for r in good],
    }
    if len({ln_kappa(r) for r in good}) != 1:
        out["ln_kappa_spread"] = [ln_kappa(r) for r in good]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--binary", action="append", required=True, help="label=path")
    parser.add_argument("--inclusive", nargs="*", default=[])
    parser.add_argument("--cases", nargs="+", required=True, help="surface:temperature")
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--jet-cost", type=float, required=True)
    parser.add_argument("--cbe-library", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    saddle, minima = proton_inputs(out.parent)
    files = {"cbe_library": Path(args.cbe_library), "proton_saddle": saddle, "proton_minima": minima}
    binaries = dict(spec.split("=", 1) for spec in args.binary)
    result = {"jet_cost": args.jet_cost, "samples": args.samples, "cases": {}}
    for case in args.cases:
        surface, temperature = case.split(":")
        result["cases"][case] = {}
        for label, binary in binaries.items():
            rows = [run_once(binary, surface, temperature, files, args.timeout) for _ in range(args.samples)]
            result["cases"][case][label] = {
                "rows": rows,
                "summary": summarise(rows, label in args.inclusive, args.jet_cost),
            }
            out.write_text(json.dumps(result, indent=1))
            print(case, label, json.dumps(result["cases"][case][label]["summary"]), flush=True)


if __name__ == "__main__":
    main()
