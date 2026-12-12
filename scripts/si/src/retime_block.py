#!/usr/bin/env python3
"""One interleaved block of fresh-process timings.

Each sample is a new interpreter, pinned to one core, with one thread.
The schedule is a shuffle of the arms inside each cycle. The seed is
recorded. Six samples make the median the mean of the 3rd and 4th sorted
values. The interval is the Hyndman-Fan type-7 interquartile range.

The log header is the machine type, the processor count, and the CPU model.
The block never records a host name.

i-PI is not in this block. Its stored runs stay as they are.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
N = 6
SEED = 20261103
CORE = 7
PIN = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# (family, key) in the order shuffled inside a cycle.
ARMS = (
    ("spectral", "150"),
    ("spectral", "300"),
    ("ffmi", "150"),
    ("ffmi", "300"),
    ("v12b_ladder", "150"),
    ("v12b_ladder", "300"),
    ("plain_newton", "150"),
    ("plain_newton", "300"),
    ("newton_krylov", "150"),
    ("newton_krylov", "300"),
    ("eckart", "2"),
    ("eckart", "4"),
    ("eckart", "8"),
    ("doublewell", "2.0"),
    ("doublewell", "1.0"),
    ("doublewell", "0.5"),
    ("doublewell", "0.25"),
)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cpu_model():
    with open("/proc/cpuinfo", encoding="ascii") as handle:
        for line in handle:
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("model name is missing from /proc/cpuinfo")


def log_header(log):
    """Machine type, processor count, and CPU model. The thread pin is not a processor count."""
    machine = subprocess.check_output(["uname", "-m"], text=True).strip()
    bare = os.environ.copy()
    for name in PIN:
        bare.pop(name, None)
    nproc = subprocess.check_output(["nproc"], env=bare, text=True).strip()
    model = cpu_model()
    lines = [
        f"uname -m: {machine}",
        f"nproc: {nproc}",
        f"cpu_model: {model}",
        f"seed: {SEED}",
        f"n: {N}",
        f"core: {CORE}",
    ]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    sys.stdout.flush()
    log.write(text)
    log.flush()
    return {"uname_m": machine, "nproc": int(nproc), "cpu_model": model}


def summarize(samples):
    """Median and type-7 interquartile range. At least six samples."""
    from stats import type7_summary

    try:
        return type7_summary(samples)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def pin():
    os.sched_setaffinity(0, {CORE})
    for name in PIN:
        os.environ[name] = "1"


def write_result(path, payload):
    Path(path).write_text(json.dumps(payload) + "\n")


def once_spectral(temperature):
    import bench_cbe_fast as bench

    _coeff, _path, rec = bench.run(float(temperature))
    score = rec["score"]
    return {
        "seconds": rec["wall_seconds"],
        "kappa": score["kappa"],
        "det_seconds": score["det_seconds"],
        "tail_seconds": score["tail_seconds"],
        "hessian": rec["calls"]["hessian"],
        "cosine_modes": rec["cosine_modes"],
        "nq": rec["nq"],
        "calls": rec["calls"],
    }


def once_eckart(ratio):
    import run_eckart as eck

    rec = eck.spectral_once(int(ratio), eck.ALPHA_H)
    return {
        "seconds": rec["seconds"],
        "kappa": rec["kappa"],
        "cosine_modes": rec["cosine_modes"],
        "hill_modes": rec["hill_modes"],
    }


def once_doublewell(v0):
    import run_doublewell as dw

    info = dw.well(float(v0))
    rec = dw.spectral_phi2(info)
    return {"seconds": rec["seconds"], "phi2": rec["phi2"], "nq": rec["nq"], "hill_modes": rec["hill_modes"]}


def _bench_h2h():
    algo = os.environ.get("H2H_ALGO")
    if not algo:
        raise SystemExit("H2H_ALGO is not set")
    import importlib.util

    path = Path(algo) / "A-spectral" / "src" / "bench_h2h.py"
    spec = importlib.util.spec_from_file_location("bench_h2h_once", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def once_multilevel(method, temperature):
    mod = _bench_h2h()
    names = {"ffmi": "ffmi", "v12b_ladder": "ladder", "plain_newton": "plain"}
    pot = mod.CBE()
    ts, u0, _gmw = mod.analytic_ts(pot, float(temperature))
    beta = mod.beta_of(float(temperature))
    limits = {300.0: 1025, 150.0: 4097}
    row = mod.one_multilevel(pot, beta, pot.masses, ts, u0, names[method], limits[float(temperature)])
    return {
        "seconds": row["wall_s"],
        "kappa": row["kappa_mid"],
        "hessian": row["calls"]["hessian"],
        "calls": row["calls"],
        "accepted": row["accepted"],
    }


def once_krylov(temperature):
    mod = _bench_h2h()
    import importlib

    pot = mod.CBE()
    ts, _u0, _gmw = mod.analytic_ts(pot, float(temperature))
    half = mod.scout_half_300() if int(float(temperature)) == 300 else mod.scout_half_150()
    sys.path.insert(0, str(mod.SCOUT / "src"))
    bead = importlib.import_module("bead")
    krylov = importlib.import_module("krylov")
    pes_mod = importlib.import_module("pes")
    x_ts, e_ts, h_ts = ts
    beta = mod.beta_of(float(temperature))
    pes = pes_mod.CBE(mode="analytic", hess_step=mod.HESS_STEP)
    import time

    t0 = time.perf_counter()
    u, e, _g, hs, hist = krylov.closed_krylov(pes, half, beta, tol=1e-8, max_iter=6, cap=0.05)
    if hs is None:
        hs = bead.frames_hess(pes, u)
    full = bead.unfold_ipi(u)
    scored = bead.kappa_closed(
        full,
        np.concatenate([e, e[::-1]]),
        np.concatenate([hs, hs[::-1]]),
        beta,
        pes.masses,
        e_ts,
        h_ts,
        x_ts,
    )
    wall = time.perf_counter() - t0
    return {
        "seconds": wall,
        "kappa": scored["kappa"],
        "hessian": pes.calls.hessian,
        "beads": scored["beads"],
        "calls": {
            "energy": pes.calls.energy,
            "gradient": pes.calls.gradient,
            "hessian": pes.calls.hessian,
        },
    }


def once(family, key):
    pin()
    if family == "spectral":
        payload = once_spectral(key)
    elif family == "eckart":
        payload = once_eckart(key)
    elif family == "doublewell":
        payload = once_doublewell(key)
    elif family == "newton_krylov":
        payload = once_krylov(key)
    else:
        payload = once_multilevel(family, key)
    payload["family"] = family
    payload["key"] = key
    return payload


def ensure_dir(env_name, prefix):
    """Directory from env_name, or a new temporary directory."""
    raw = os.environ.get(env_name)
    path = Path(raw) if raw else Path(tempfile.mkdtemp(prefix=prefix))
    path.mkdir(parents=True, exist_ok=True)
    os.environ[env_name] = str(path)
    return path


def log_file():
    """Log path from RETIME_LOG, or a file in a new temporary directory."""
    raw = os.environ.get("RETIME_LOG")
    if raw:
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return Path(tempfile.mkdtemp(prefix="retime-log-")) / "retime.log"


def spawn(family, key, result):
    env = os.environ.copy()
    for name in PIN:
        env[name] = "1"
    if not env.get("NUMBA_CACHE_DIR"):
        env["NUMBA_CACHE_DIR"] = tempfile.mkdtemp(prefix="numba-cache-")
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        "taskset", "-c", str(CORE),
        sys.executable, str(Path(__file__).resolve()),
        "--once", family, key,
        "--result", str(result),
    ]
    proc = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"run failed: {family} {key}")
    return json.loads(Path(result).read_text())


def load(name):
    return json.loads((REPO / "data" / name).read_text())


def save(name, doc):
    path = REPO / "data" / name
    path.write_text(json.dumps(doc, indent=2) + "\n")


def close_enough(got, exp, label):
    if exp == 0:
        ok = got == 0
    else:
        ok = abs(got - exp) / abs(exp) <= 1e-9
    if not ok:
        raise SystemExit(f"{label} changed: got {got!r} stored {exp!r}")


def apply_records(groups, host):
    spec = load("cbe-analytic.json")
    h2h = load("h2h-analytic.json")
    for T in ("150", "300"):
        rows = groups[("spectral", T)]
        stored = spec["t" + T]
        close_enough(rows[0]["kappa"], stored["score"]["kappa"], f"spectral {T} kappa")
        close_enough(rows[0]["hessian"], stored["calls"]["hessian"], f"spectral {T} hessians")
        if rows[0]["cosine_modes"] != stored["runs"][0]["cosine_modes"]:
            raise SystemExit(f"spectral {T} cosine count changed")
        if rows[0]["nq"] != stored["runs"][0]["nq"]:
            raise SystemExit(f"spectral {T} nq changed")
        stored["wall_time"] = summarize([r["seconds"] for r in rows])
        stored["det_seconds"] = summarize([r["det_seconds"] for r in rows])
        stored["tail_seconds"] = summarize([r["tail_seconds"] for r in rows])
        stored["runs"] = [
            {"cosine_modes": r["cosine_modes"], "nq": r["nq"], "wall_seconds": r["seconds"],
             "calls": r["calls"]}
            for r in rows
        ]
        wall = stored["wall_time"]
        h2h["spectral"][T]["wall_s"] = wall
        h2h["spectral"][T]["calls"] = stored["calls"]
    for method in ("ffmi", "v12b_ladder", "plain_newton", "newton_krylov"):
        for T in ("150", "300"):
            rows = groups[(method, T)]
            slot = h2h["cases"][T]["methods"][method]
            close_enough(rows[0]["kappa"], slot["kappa"], f"{method} {T} kappa")
            if "hessian" in rows[0] and slot["calls"].get("hessian") is not None:
                close_enough(rows[0]["hessian"], slot["calls"]["hessian"], f"{method} {T} hessians")
            slot["wall_s"] = summarize([r["seconds"] for r in rows])
    spec["host"] = host
    spec["command"] = "python3 scripts/si/src/retime_block.py"
    h2h["host"] = host
    h2h["command"] = "python3 scripts/si/src/retime_block.py"
    save("cbe-analytic.json", spec)
    save("h2h-analytic.json", h2h)

    eck = load("eckart.json")
    by_ratio = {2: 0, 4: 1, 8: 2}
    for ratio, index in by_ratio.items():
        rows = groups[("eckart", str(ratio))]
        stored = eck["rows"][index]
        close_enough(rows[0]["kappa"], stored["spectral"]["kappa"], f"eckart {ratio} kappa")
        stored["spectral_time"] = summarize([r["seconds"] for r in rows])
    eck["host"] = host
    eck["command"] = "python3 scripts/si/src/retime_block.py"
    save("eckart.json", eck)

    dw = load("doublewell.json")
    wanted = {"2.0": 2.0, "1.0": 1.0, "0.5": 0.5, "0.25": 0.25}
    for key, v0 in wanted.items():
        rows = groups[("doublewell", key)]
        stored = next(r for r in dw["rows"] if r["V0"] == v0)
        close_enough(rows[0]["phi2"], stored["spectral"]["phi2"], f"doublewell {key} phi2")
        stored["spectral_time"] = summarize([r["seconds"] for r in rows])
    dw["host"] = host
    dw["command"] = "python3 scripts/si/src/retime_block.py"
    save("doublewell.json", dw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", nargs=2)
    parser.add_argument("--result")
    args = parser.parse_args()
    if args.once:
        payload = once(args.once[0], args.once[1])
        write_result(args.result, payload)
        return

    ensure_dir("NUMBA_CACHE_DIR", "numba-cache-")
    sys.path.insert(0, str(SRC))
    from hoststamp import begin, finish

    log_path = log_file()
    with log_path.open("w", encoding="utf-8") as log:
        header = log_header(log)
        pin()
        host = begin()
        rng = np.random.default_rng(SEED)
        schedule = []
        for cycle in range(1, N + 1):
            order = list(ARMS)
            rng.shuffle(order)
            for family, key in order:
                schedule.append({"cycle": cycle, "family": family, "key": key})
        groups = {(family, key): [] for family, key in ARMS}
        scratch = ensure_dir("RETIME_SCRATCH", "retime-once-")
        for i, step in enumerate(schedule):
            result = scratch / f"{i:03d}.json"
            start = utc()
            payload = spawn(step["family"], step["key"], result)
            end = utc()
            step["utc_start"] = start
            step["utc_end"] = end
            step["seconds"] = payload["seconds"]
            groups[(step["family"], step["key"])].append(payload)
            line = f"cycle {step['cycle']} {step['family']} {step['key']} {payload['seconds']:.6f} s {start} {end}\n"
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        finish(host)
        apply_records(groups, host)
        block = {
            "command": "python3 scripts/si/src/retime_block.py",
            "seed": SEED,
            "n": N,
            "median": "mean of the 3rd and 4th sorted samples",
            "iqr": "Hyndman-Fan type 7",
            "fresh_process": True,
            "core": CORE,
            "thread_pinning": {name: "1" for name in PIN},
            "header": header,
            "host": host,
            "arm_order_before_shuffle": [list(a) for a in ARMS],
            "schedule": schedule,
            "summary": {
                f"{family}:{key}": summarize([r["seconds"] for r in rows])
                for (family, key), rows in groups.items()
            },
        }
        out = REPO / "data" / "records" / "block.json"
        out.write_text(json.dumps(block, indent=2) + "\n")
        log.write(f"wrote {out}\n")
        for key, summary in block["summary"].items():
            log.write(f"{key} median {summary['median']:.6g} iqr {summary['iqr']:.6g}\n")


if __name__ == "__main__":
    main()
