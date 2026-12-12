"""Recompute the H + CH4 ring ladders on the same inverse-temperature scale."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from audit import cbe, check, close, read
from compiled import compiler_environment
from records import manifest
from software import check as verify_software


TAG = "v0.7.0"
KB = 3.1668152e-6
SOLVER_KB = 3.1668115634556e-6
START = {300: 64, 150: 128, 100: 256}
STOP = 16384
# All trials use the same beta for the ring. Only the starting orbit and the
# stopping request change. At large N, spring differences limit the residual.
TRIALS = {
    "loose": (KB / SOLVER_KB, 1e-10),
    "matched": (KB / SOLVER_KB, 1e-12),
    "nominal": (1.0, 1e-12),
}


def ladder(temperature, entries):
    header, *rungs, bracket = entries
    check(header["kind"] == "header" and bracket["kind"] == "bracket", "ladder format")
    check(all(row["kind"] == "rung" for row in rungs), "unexpected ring record")
    check("refused" not in bracket, bracket.get("refused", "missing extrapolation"))
    check(rungs[0]["N"] == START[temperature], "missing first rung")
    check(all(row["gradient"] <= 1e-10 for row in rungs), "ring residual")
    key = str(temperature)
    record = dict(header=header, rungs=rungs, bracket=bracket)
    result = cbe(dict(record_beta={key: record}, reference={key: bracket}), (key,))[key]
    if temperature != 100:
        ref = read("records/data/records/cbe-jet-ring.json")["reference"][key]
        close(result["midpoint"], ref["kappa_mid"], "repeat at matched beta", rtol=1e-7)
    return record


def run(output, trial):
    ratio, target = TRIALS[trial]
    verify_software(manifest("config/software.sha256"))
    crate = Path(f"Software/releases/{TAG}/crates/spectral-instanton").resolve()
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(Path("build/cargo-ring").resolve()))
    env["RAYON_NUM_THREADS"] = os.environ.get("CARGO_BUILD_JOBS", "1")
    with tempfile.TemporaryDirectory(dir="build") as directory:
        env = compiler_environment(Path(directory).resolve(), env)
        subprocess.run(["cargo", "build", "--release", "--locked", "--bin", "si-cbe-ring",
                        "--features", "cbe-surface"], cwd=crate, env=env, check=True)
        executable = Path(env["CARGO_TARGET_DIR"]) / "release" / "si-cbe-ring"
        records = {}
        for temperature in (100, 150, 300):
            n = START[temperature]
            counts = []
            while n <= STOP:
                counts.append(str(n))
                n *= 2
            cmd = [executable, "--temperature", repr(temperature * ratio),
                   "--saddle", crate / "testdata/cbe_saddle_x.f64", "--beads", ",".join(counts),
                   "--target", repr(target), "--beta", repr(1 / (KB * temperature))]
            raw = subprocess.check_output(cmd, env=env, text=True, cwd=directory)
            rows = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
            path = Path(f"build/cbe-ring-{trial}-{temperature}.json")
            path.write_text(json.dumps(rows, indent=2) + "\n")
            records[str(temperature)] = ladder(temperature, rows)
            print(temperature, rows[-1], flush=True)
        report = dict(tag=TAG, trial=trial, target=target, record_beta=records)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
