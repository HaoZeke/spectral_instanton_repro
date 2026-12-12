#!/usr/bin/env python3
"""Matched presubmission timing with the extended i-PI bead ladder."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from constants import LN_KAPPA_BAR

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
TEMPERATURES = ("150", "300")
ARMS = ("spectral", "ipi")
SAMPLES = 8
IPI_COMMIT = "1d7a041554e5c069d8c1e5b68c06b90e45db7af6"
START_FACTOR = 16
MAX_FACTOR = 2048
MAX_FORCES = 1_000_000
IPI_STEPS = 20
# 150 K judge reference comes from the reference table.
# It is not an independent referee value.


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipi-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--core", type=int, required=True)
    parser.add_argument("--once", choices=ARMS)
    parser.add_argument("--temperature", choices=TEMPERATURES)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    child = (args.once, args.temperature, args.result)
    if any(value is not None for value in child) and not all(value is not None for value in child):
        parser.error("--once, --temperature and --result must be supplied together")
    return args


def pin(core):
    os.sched_setaffinity(0, {core})
    for key in THREAD_KEYS:
        os.environ[key] = "1"


def git_commit(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def reference(temperature):
    sys.path.insert(0, str(SRC))
    # The presub11 records were judged against the even-power extrapolation
    # at the 1e-4 bar of that benchmark; keep that target for them.
    from references import cbe_extrapolation_check

    return cbe_extrapolation_check()[temperature]


def bar():
    return LN_KAPPA_BAR


OOM_RE = re.compile(
    r"(oom-kill|out of memory|killed process|memory cgroup)",
    re.IGNORECASE,
)
KILLED_RE = re.compile(
    r"Killed process (\d+) \([^)]*\) .*?anon-rss:(\d+)kB",
    re.IGNORECASE,
)


def dmesg_oom_fields(lines):
    count = 0
    killed = []
    for line in lines:
        if OOM_RE.search(line) is None:
            continue
        count += 1
        match = KILLED_RE.search(line)
        if match is None:
            continue
        try:
            pid = int(match.group(1))
            anon_rss_kb = int(match.group(2))
        except ValueError:
            continue
        killed.append(
            {
                "pid": pid,
                "anon_rss_kb": anon_rss_kb,
            }
        )
    return {
        "dmesg_oom_count": count,
        "dmesg_oom_killed": killed,
    }


def judge(ln_kappa, temperature):
    target = float(reference(temperature)["log_kappa"])
    error = None if ln_kappa is None else float(ln_kappa - target)
    return {
        "reference_ln_kappa": target,
        "ln_kappa_error": error,
        "meets_bar": error is not None and abs(error) <= bar(),
    }


def once_spectral(temperature):
    sys.path.insert(0, str(SRC))
    import bench_cbe_fast as bench

    _coeff, _path, record = bench.run(float(temperature))
    ln_kappa = float(record["score"]["log_kappa"])
    result = {
        "converged_ln_kappa": ln_kappa,
        "optimization_converged": True,
        "cosine_modes": int(record["cosine_modes"]),
        "hill_modes": int(record["score"]["modes"]),
    }
    result.update(judge(ln_kappa, temperature))
    return result


def fits(full_beads, ln_kappa):
    import numpy as np

    p = np.asarray(full_beads, dtype=np.float64)
    values = np.asarray(ln_kappa, dtype=np.float64)
    x2 = 1.0 / p**2
    quadratic, *_ = np.linalg.lstsq(
        np.column_stack([np.ones_like(x2), x2]), values, rcond=None
    )
    quartic = None
    if len(values) >= 3:
        quartic_fit, *_ = np.linalg.lstsq(
            np.column_stack([np.ones_like(x2), x2, x2**2]), values, rcond=None
        )
        quartic = float(quartic_fit[0])
    return float(quadratic[0]), quartic


def on_own_bar(ln_kappa, quadratic, quartic):
    if abs(ln_kappa - quadratic) < bar():
        return "p2"
    if quartic is not None and abs(ln_kappa - quartic) < bar():
        return "p4"
    return None


def fit_status(rows):
    good = [row for row in rows if row["optimization_converged"]]
    if len(good) < 2:
        return None, None, None, None
    quadratic, quartic = fits(
        [row["full_beads"] for row in good],
        [row["ln_kappa"] for row in good],
    )
    for row in good:
        model = on_own_bar(row["ln_kappa"], quadratic, quartic)
        if model is not None:
            return quadratic, quartic, model, row["full_beads"]
    return quadratic, quartic, None, None


def continued_xml(temperature, nbeads, prefix, initial):
    import retime_matched as matched
    import run_ipi_cbe as ipi
    from spectral import KB_DEFAULT

    ipi_temperature = temperature * KB_DEFAULT / ipi.KB
    text = matched.doc_input_xml(ipi_temperature, nbeads, prefix)
    if initial:
        return text
    return text.replace(
        "<file mode='xyz'> ts.xyz </file>",
        "<file mode='xyz'> init.xyz </file>",
    ).replace(
        "shape='(18, 18)'> hessian.dat </hessian>",
        f"shape='(18, {18 * nbeads})'> hessian.dat </hessian>",
    )


def force_count(path):
    if not path.exists():
        return 0
    return int(path.read_text().strip() or "0")


def run_rung(work, temperature, nbeads, previous, factor):
    import numpy as np
    import run_ipi_cbe as ipi
    from ipi.utils.tools.instanton_interpolation import interpolate_instanton

    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tag = f"a{int(temperature)}n{nbeads}p{os.getpid()}"
    count_path = work / "force.count"
    os.environ["IPI_FORCE_COUNT"] = str(count_path)
    if previous is None:
        saddle = np.load(ipi.SADDLE)
        ipi.write_ts(work, saddle["x"], saddle["h"])
        (work / "input.xml").write_text(
            continued_xml(temperature, nbeads, tag, True)
        )
    else:
        here = Path.cwd()
        try:
            os.chdir(work)
            interpolate_instanton(
                chk=str(previous),
                input_geo="None",
                input_hess="None",
                nbeadsNew=nbeads,
            )
        finally:
            os.chdir(here)
        geometry = work / "new_instanton.xyz"
        hessian = work / "new_hessian.dat"
        if not geometry.exists() or not hessian.exists():
            return {
                "factor": factor,
                "half_beads": nbeads,
                "full_beads": 2 * nbeads,
                "forces": 0,
                "wall_s": 0.0,
                "ln_kappa": None,
                "optimization_converged": False,
            }, None
        geometry.replace(work / "init.xyz")
        hessian.replace(work / "hessian.dat")
        (work / "input.xml").write_text(
            continued_xml(temperature, nbeads, tag, False)
        )
    info = ipi.run_one(work, temperature, nbeads, IPI_STEPS, tag)
    restart = work / "RESTART"
    converged = bool(info["converged_marker"]) and restart.exists()
    ln_kappa = None
    if converged:
        try:
            ln_kappa = float(ipi.score(work, temperature)["log_kappa"])
        except Exception:
            converged = False
    row = {
        "factor": factor,
        "half_beads": nbeads,
        "full_beads": 2 * nbeads,
        "forces": force_count(count_path),
        "wall_s": float(info["seconds"]),
        "ln_kappa": ln_kappa,
        "optimization_converged": converged,
    }
    return row, restart if restart.exists() else None


def once_ipi(temperature, ipi_root, scratch, run_index):
    os.environ["IPI"] = str(ipi_root)
    os.environ["IPI_WORK"] = str(scratch / "ipi")
    sys.path.insert(0, str(SRC))
    import run_ipi_cbe as ipi

    temperature_value = float(temperature)
    rows = []
    previous = None
    total_forces = 0
    factor = START_FACTOR
    stop_reason = None
    while factor <= MAX_FACTOR and total_forces < MAX_FORCES:
        nbeads = max(2, int(round(factor * 300.0 / temperature_value)))
        work = (
            ipi.WORK
            / f"sample-{run_index:02d}"
            / f"t{temperature}"
            / f"n{nbeads}"
        )
        row, restart = run_rung(
            work, temperature_value, nbeads, previous, factor
        )
        rows.append(row)
        total_forces += row["forces"]
        if restart is not None:
            previous = restart
        quadratic, quartic, model, reached = fit_status(rows)
        if model is not None:
            stop_reason = "own_bar"
            break
        if total_forces >= MAX_FORCES:
            stop_reason = "force_cap"
            break
        factor *= 2
    if stop_reason is None:
        stop_reason = "factor_cap"
    return ladder_result(rows, temperature, stop_reason, total_forces)


def ladder_result(rows, temperature, stop_reason, total_forces):
    quadratic, quartic, model, reached = fit_status(rows)
    if model == "p2":
        reported = quadratic
    elif model == "p4":
        reported = quartic
    else:
        reported = quartic if quartic is not None else quadratic
    result = {
        "converged_ln_kappa": reported,
        "optimization_converged": all(
            row["optimization_converged"] for row in rows
        ),
        "ladder_meets_own_bar": model is not None,
        "ladder_model": model,
        "ladder_reached_full_beads": reached,
        "ladder_stop_reason": stop_reason,
        "ladder_total_forces": total_forces,
        "quadratic_limit": quadratic,
        "quartic_limit": quartic,
        "ladder": rows,
    }
    if model is None:
        raise ValueError("missing ladder model")
    result.update(judge(reported, temperature))
    return result


def run_once(args):
    pin(args.core)
    if args.once == "spectral":
        payload = once_spectral(args.temperature)
    else:
        payload = once_ipi(
            args.temperature,
            args.ipi_root,
            args.scratch,
            int(args.result.stem),
        )
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(payload) + "\n")


def schedule():
    plan = []
    for cycle in range(1, SAMPLES + 1):
        temperatures = TEMPERATURES if cycle % 2 else tuple(reversed(TEMPERATURES))
        arms = ARMS if cycle % 2 else tuple(reversed(ARMS))
        for temperature in temperatures:
            for arm in arms:
                plan.append(
                    {"cycle": cycle, "temperature": temperature, "arm": arm}
                )
    return plan


def cpu_model():
    with open("/proc/cpuinfo", encoding="ascii") as handle:
        for line in handle:
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("CPU model is unavailable")


def memory_kib():
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    raise RuntimeError("physical memory is unavailable")


def os_name():
    values = {}
    with open("/etc/os-release", encoding="utf-8") as handle:
        for line in handle:
            if "=" in line:
                key, value = line.rstrip("\n").split("=", 1)
                values[key] = value.strip('"')
    return values.get("PRETTY_NAME", platform.system())


def ipi_version(ipi_root):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import ipi; print(ipi.__version__)"
    )
    return subprocess.check_output(
        [sys.executable, "-c", code, str(ipi_root)], text=True
    ).strip()


def campaign_header(ipi_root, core):
    model = cpu_model()
    memory = memory_kib()
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    identity = hashlib.sha256(
        f"{model}\0{memory}\0{boot_id}".encode("utf-8")
    ).hexdigest()
    compiler = {
        "python": f"Python {platform.python_version()}",
        "gfortran": subprocess.check_output(
            ["gfortran", "--version"], text=True
        ).splitlines()[0],
    }
    import numpy
    import scipy

    return {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-a",
        "started_at": now(),
        "machine": {
            "identity_sha256": identity,
            "cpu_model": model,
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "physical_memory_kib": memory,
            "os": os_name(),
            "kernel": platform.release(),
        },
        "compiler": compiler,
        "libraries": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "ipi": {
            "version": ipi_version(ipi_root),
            "commit": git_commit(ipi_root),
        },
        "spectral_instanton_sha": git_commit(REPO),
        "samples_per_arm": SAMPLES,
        "ln_kappa_bar": bar(),
        "thread_setting": {key: "1" for key in THREAD_KEYS},
        "affinity": [core],
        "ladder_protocol": {
            "start_factor": START_FACTOR,
            "maximum_factor": MAX_FACTOR,
            "maximum_force_requests": MAX_FORCES,
            "half_beads": "factor * 300 / temperature",
            "stop": "first rung within the bar of the p2 or p4 intercept",
        },
    }


def spawn(args, step, index):
    result = args.scratch / "results" / f"{index:03d}.json"
    command = [
        "taskset",
        "-c",
        str(args.core),
        sys.executable,
        str(Path(__file__).resolve()),
        "--ipi-root",
        str(args.ipi_root),
        "--scratch",
        str(args.scratch),
        "--samples-output",
        str(args.samples_output),
        "--summary-output",
        str(args.summary_output),
        "--core",
        str(args.core),
        "--once",
        step["arm"],
        "--temperature",
        step["temperature"],
        "--result",
        str(result),
    ]
    started_at = now()
    start = time.perf_counter()
    proc = subprocess.run(command, cwd=REPO, text=True, capture_output=True)
    wall = time.perf_counter() - start
    ended_at = now()
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(
            f"sample failed: {step['arm']} at {step['temperature']} K"
        )
    payload = json.loads(result.read_text())
    record = {
        "record_type": "sample",
        "run_order_index": index,
        "cycle": step["cycle"],
        "arm": step["arm"],
        "temperature_K": int(step["temperature"]),
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": wall,
        "converged_ln_kappa": payload["converged_ln_kappa"],
        "bar_verdict": "meets" if payload["meets_bar"] else "misses",
        "meets_bar": payload["meets_bar"],
        "thread_setting": {key: "1" for key in THREAD_KEYS},
        "affinity": [args.core],
    }
    for key, value in payload.items():
        if key not in record:
            record[key] = value
    return record


def compact_summary(values):
    sys.path.insert(0, str(SRC))
    from stats import type7_summary

    full = type7_summary(values)
    return {
        "n": full["n"],
        "median": full["median"],
        "q1_type7": full["q1_type7"],
        "q3_type7": full["q3_type7"],
        "iqr": full["iqr"],
    }


def bar_outcome(rows):
    meets = sum(row["meets_bar"] for row in rows)
    if meets == len(rows):
        return "meets"
    if meets == 0:
        return "misses"
    return "mixed"


def exhausted_own_budget(row):
    return (
        not row["ladder_meets_own_bar"]
        and row["ladder_stop_reason"] in {"factor_cap", "force_cap"}
    )


def ratio_is_lower_bound(rows):
    return all(exhausted_own_budget(row) for row in rows)


def build_summary(groups, header):
    from scipy.stats import mannwhitneyu

    temperatures = {}
    for temperature in TEMPERATURES:
        spectral = groups[("spectral", temperature)]
        ipi = groups[("ipi", temperature)]
        spectral_wall = compact_summary([row["wall_s"] for row in spectral])
        ipi_wall = compact_summary([row["wall_s"] for row in ipi])
        spectral_ln = compact_summary(
            [row["converged_ln_kappa"] for row in spectral]
        )
        ipi_values = [
            row["converged_ln_kappa"]
            for row in ipi
            if row["converged_ln_kappa"] is not None
        ]
        ipi_ln = compact_summary(ipi_values) if len(ipi_values) >= 6 else None
        meets = sum(row["meets_bar"] for row in ipi)
        outcome = bar_outcome(ipi)
        ratio = ipi_wall["median"] / spectral_wall["median"]
        lower_bound = ratio_is_lower_bound(ipi)
        temperatures[temperature] = {
            "spectral": {
                "wall_s": spectral_wall,
                "ln_kappa": spectral_ln,
                "bar_outcome": bar_outcome(spectral),
            },
            "ipi": {
                "wall_s": ipi_wall,
                "ln_kappa": ipi_ln,
                "bar_outcome": outcome,
                "runs_meeting_bar": meets,
                "runs_total": len(ipi),
            },
            "ipi_over_spectral_ratio": ratio,
            "ratio_is_lower_bound": lower_bound,
            "ratio_statement": (
                "lower bound because every i-PI run exhausted its ladder "
                "budget before meeting its own convergence bar"
                if lower_bound
                else "matched-accuracy timing ratio"
            ),
            "mann_whitney_two_sided_p": float(
                mannwhitneyu(
                    [row["wall_s"] for row in spectral],
                    [row["wall_s"] for row in ipi],
                    alternative="two-sided",
                    method="exact",
                ).pvalue
            ),
        }
    return {
        "campaign": header["campaign"],
        "machine_identity_sha256": header["machine"]["identity_sha256"],
        "samples_per_arm": SAMPLES,
        "quartiles": "Hyndman-Fan type 7",
        "ln_kappa_bar": bar(),
        "temperatures": temperatures,
    }


def main():
    args = arguments()
    args.ipi_root = args.ipi_root.resolve()
    args.scratch = args.scratch.resolve()
    args.samples_output = args.samples_output.resolve()
    args.summary_output = args.summary_output.resolve()
    if args.once:
        run_once(args)
        return
    if git_commit(args.ipi_root) != IPI_COMMIT:
        raise SystemExit(f"i-PI must be checked out at {IPI_COMMIT}")
    if ipi_version(args.ipi_root) != "3.3.1":
        raise SystemExit("i-PI must report version 3.3.1")
    if not (args.ipi_root / "drivers" / "f90" / "driver.x").is_file():
        raise SystemExit("the i-PI Fortran driver is not built")
    pin(args.core)
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    header = campaign_header(args.ipi_root, args.core)
    args.samples_output.write_text(json.dumps(header) + "\n")
    groups = {
        (arm, temperature): []
        for arm in ARMS
        for temperature in TEMPERATURES
    }
    for index, step in enumerate(schedule(), start=1):
        record = spawn(args, step, index)
        groups[(step["arm"], step["temperature"])].append(record)
        with args.samples_output.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record) + "\n")
        print(
            f"{index:02d} {step['temperature']} K {step['arm']} "
            f"{record['wall_s']:.6f} s {record['bar_verdict']}",
            flush=True,
        )
    summary = build_summary(groups, header)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
