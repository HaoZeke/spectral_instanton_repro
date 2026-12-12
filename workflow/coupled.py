"""Separate changes in inverse temperature from numerical error on the coupled well."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from audit import check, close, read
from records import manifest
from software import check as verify_software


RECORD = Path("measurements/coupled-beta.json")
TAG = "v0.11.0"
KB_REF = 3.1668152e-6
KB_SOLVER = 3.1668115634556e-6
# The comparison points from cold.rs are numerical pins, not experimental data.
PINS = {150: 1114.397094521986, 100: 2150.6218435445658}


def settings():
    for temperature, pin in PINS.items():
        yield temperature, pin, "nominal", float(temperature)
        yield temperature, pin, "matched", temperature * (KB_REF / KB_SOLVER)


def compare(data):
    check(data["tag"] == TAG, "coupled well version")
    rows = []
    for case, row in zip(settings(), data["measurements"], strict=True):
        t, pin, kind, requested = case
        check(row["route"] == "cold_ln_kappa", "coupled surface")
        close(row["temperature_K"], requested, "temperature", rtol=2e-15)
        beta = 1.0 / (KB_SOLVER * requested)
        beta_reference = 1.0 / (KB_REF * t)
        if kind == "matched":
            close(beta, beta_reference, "inverse temperature", rtol=2e-15)
        delta = row["ln_kappa"] - pin
        error = math.expm1(delta)
        estimate = row["bar"]
        counts = row["evaluation_counts"]
        check(counts["surface_calls"]["optimization"] == row["forces"], "force count")
        products = sum(record["directional_jet"] for record in counts["operations"].values())
        check(products == row["hvps"], "product count")
        check(estimate > 0 and math.isfinite(estimate), "missing estimate")
        if kind == "matched":
            check(abs(delta) <= estimate, f"{t} K difference exceeds estimated error")
        rows.append(dict(reference_K=t, comparison=kind, solver_K=requested,
                         beta=beta, beta_reference=beta_reference, log_kappa=row["ln_kappa"],
                         pin=pin, estimate=estimate, relative_error=error, forces=row["forces"],
                         products=products, equivalents=row["forces"] + 2 * products))
    return rows


def report():
    rows = compare(read(RECORD))
    with Path("results/csv/coupled-beta.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = []
    for row in rows:
        key = f'coupled.{row["reference_K"]}.{row["comparison"]}'
        lines.extend([
            rf'\defV{{{key}.rel}}{{\num{{{row["relative_error"]:+.3e}}}}}',
            rf'\defV{{{key}.equiv}}{{\num{{{row["equivalents"]}}}}}',
            rf'\defV{{{key}.temperature}}{{\num{{{row["solver_K"]:.9f}}}}}',
        ])
    Path("results/coupled.tex").write_text("\n".join(lines) + "\n")


def repeat(path):
    verify_software(manifest("config/software.sha256"))
    crate = Path(f"Software/releases/{TAG}/crates/spectral-instanton").resolve()
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(Path("build/cargo-coupled").resolve()))
    env["RAYON_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(dir="build") as directory:
        from compiled import compiler_environment
        env = compiler_environment(Path(directory).resolve(), env)
        subprocess.run(["cargo", "build", "--release", "--locked", "--bin", "si_h2h_host",
                        "--features", "cbe-surface"], cwd=crate, env=env, check=True)
        executable = Path(env["CARGO_TARGET_DIR"]) / "release" / "si_h2h_host"
        measured = []
        for *_, temperature in settings():
            output = subprocess.check_output([executable, "coupled-cold", repr(temperature)],
                                              env=env, text=True, cwd=directory)
            measured.append(json.loads(output.splitlines()[-1]))
    data = {"tag": TAG, "measurements": measured}
    for actual, recorded in zip(compare(data), compare(read(RECORD)), strict=True):
        close(actual["log_kappa"], recorded["log_kappa"], "coupled repeat",
              atol=actual["estimate"] + recorded["estimate"], rtol=0.0)
    path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        report()
    else:
        repeat(Path(sys.argv[1]))
