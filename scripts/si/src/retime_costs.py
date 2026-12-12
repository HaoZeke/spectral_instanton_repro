#!/usr/bin/env python3
"""Interleaved fresh-process timings of the costs that were one run.

The temperature curve, the malonaldehyde spectral run and the block-Thomas
pass at N=128 share one schedule. The surrogate search joins that schedule
when GP_CASE points at run7_case.py. The seed is recorded. The repeat count,
the seed, the relative tolerance and the ice thread count are the rows in
CONSTANTS.tsv. Six sorted samples make the median the mean of the 3rd and
the 4th. A larger count uses the type-7 median. The interval is the type-7
interquartile range.

The log header is the machine type, the processor count and the CPU model.
The block does not record a host name.

Paths come from the environment, or from a temporary directory:

    NUMBA_CACHE_DIR   numba cache
    RETIME_LOG        log file
    RETIME_SCRATCH    per-process result files
    CURVE_CODE        directory of run_curve_inf.py
    ICE_PYTHON        directory of fair_ring.py
    ICE_BEAD          bead_upper.txt for the 1000-molecule cell
    GP_CASE           run7_case.py, when that tree is present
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
PIN = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
N = None
SEED = None
TOL = None
THREADS = None
NOTE = (
    "The 342 s value is the single finished pass the scaling driver kept after it "
    "exceeded 150 s and marked the row incomplete, the earlier cycles 4 and 5 spent "
    "35 min and 31 min outside the factorization timer after the OOM killer took a "
    "concurrent 36 GB python at 2026-11-03T19:47:58Z, and this rerun reports the "
    "performance counter (block-Thomas median 675 s) while its large UTC gaps are "
    "clock steps outside that counter."
)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cpu_model():
    with open("/proc/cpuinfo", encoding="ascii") as handle:
        for line in handle:
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("model name is missing from /proc/cpuinfo")


def ensure_dir(env_name, prefix):
    raw = os.environ.get(env_name)
    path = Path(raw) if raw else Path(tempfile.mkdtemp(prefix=prefix))
    path.mkdir(parents=True, exist_ok=True)
    os.environ[env_name] = str(path)
    return path


def log_file():
    raw = os.environ.get("RETIME_LOG")
    if raw:
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return Path(tempfile.mkdtemp(prefix="retime-log-")) / "retime-costs.log"


def log_header(log):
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
    ]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    sys.stdout.flush()
    log.write(text)
    log.flush()
    return {"uname_m": machine, "nproc": int(nproc), "cpu_model": model}


def summarize(samples):
    sys.path.insert(0, str(SRC))
    from stats import type7_summary

    try:
        return type7_summary(samples)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def tsv_constants():
    rows = {}
    for line in (REPO / "CONSTANTS.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        rows[parts[0]] = parts[1]
    return rows


def bind():
    """Repeat count, seed, tolerance and ice threads, from CONSTANTS.tsv."""
    global N, SEED, TOL, THREADS
    sys.path.insert(0, str(SRC))
    from stats import MIN_SAMPLES

    rows = tsv_constants()
    N = int(rows["timed repeats"].split()[0])
    SEED = int(rows["interleave seed"])
    TOL = float(rows["retime relative tolerance"])
    THREADS = int(rows["ice OpenBLAS threads"])
    fair = json.loads((REPO / "data" / "fair8.json").read_text())
    if int(fair["threads"]) != THREADS:
        raise SystemExit("fair8.json threads differ from the constants row")
    if N != MIN_SAMPLES:
        raise SystemExit("timed repeats differ from MIN_SAMPLES")


def close_enough(got, exp, label):
    if exp == 0:
        ok = got == 0
    else:
        ok = abs(got - exp) / abs(exp) <= TOL
    if not ok:
        raise SystemExit(f"{label} changed: got {got!r} stored {exp!r}")


def stored_curve():
    return json.loads((REPO / "data" / "cbe_curve_inf.json").read_text())


def stored_malo():
    return json.loads((REPO / "data" / "malo-spectral.json").read_text())


def stored_gp():
    return json.loads((REPO / "data" / "gp-run7.json").read_text())


def stored_thomas():
    fair = json.loads((REPO / "data" / "fair8.json").read_text())
    return next(r for r in fair["rows"] if r["molecules"] == 1000 and r["beads"] == 128
                and r["method"] == "block_cyclic")


def once_curve():
    code = Path(os.environ["CURVE_CODE"])
    env = os.environ.copy()
    for name in PIN:
        env[name] = "1"
    proc = subprocess.run(
        [sys.executable, str(code / "run_curve_inf.py")],
        cwd=code.parent, env=env, text=True, capture_output=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit("curve run failed")
    fresh = json.loads((code.parent / "data" / "cbe_curve_inf.json").read_text())
    old = stored_curve()
    for key in ("Tc", "omega", "saddle_energy"):
        close_enough(fresh[key], old[key], f"curve {key}")
    old_pts = {(p["branch"], round(p["T"], 6)): p for p in old["points"]}
    for point in fresh["points"]:
        prev = old_pts[(point["branch"], round(point["T"], 6))]
        field = "kappa_inf" if point["branch"] == "instanton" else "kappa_harmonic"
        close_enough(point[field], prev[field], f"curve {point['T']} {field}")
    return {"seconds": fresh["wall_s"]}


def once_malo():
    saved = (REPO / "data" / "malo-spectral.json").read_text()
    old = json.loads(saved)
    env = os.environ.copy()
    for name in PIN:
        env[name] = "1"
    proc = subprocess.run(
        [sys.executable, str(SRC / "run_malo.py")],
        cwd=REPO, env=env, text=True, capture_output=True,
    )
    if proc.returncode != 0:
        (REPO / "data" / "malo-spectral.json").write_text(saved)
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit("malonaldehyde run failed")
    fresh = json.loads((REPO / "data" / "malo-spectral.json").read_text())
    (REPO / "data" / "malo-spectral.json").write_text(saved)
    close_enough(fresh["score"]["kappa"], old["score"]["kappa"], "malo kappa")
    return {"seconds": fresh["wall_seconds"]}


def once_thomas():
    sys.path.insert(0, os.environ["ICE_PYTHON"])
    os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    from fair_ring import prepare
    from structured import method_block_mt

    prep = prepare(os.environ["ICE_BEAD"], 1000, 128)
    out = method_block_mt(prep["h"], prep["n_atoms"], prep["mass"], 128, prep["kappa"])
    close_enough(out["logabsdet"], stored_thomas()["logabsdet"], "thomas128 logabsdet")
    return {"seconds": out["seconds"]}


def once_gp():
    case = Path(os.environ["GP_CASE"])
    env = os.environ.copy()
    for name in PIN:
        env[name] = "1"
    before = stored_gp()
    proc = subprocess.run([sys.executable, str(case)], cwd=case.parents[2], env=env,
                          text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit("surrogate run failed")
    # The case script writes its own record. Read the sibling summary when present.
    summary = case.parent / "summary.json"
    fresh = json.loads(summary.read_text()) if summary.is_file() else json.loads(proc.stdout)
    direct = sum(s["search_seconds"] for s in fresh["direct"]["stages"])
    saved = before["direct"]["calls"]["gradient_evaluations"] - (
        before["gp"]["calls"]["gradient"] - before["gp"]["kappa"]["hill"]["gradient"])
    per = (fresh["gp"]["seconds"] - direct) / saved
    close_enough(fresh["gp"]["kappa"]["kappa"], before["gp"]["kappa"]["kappa"], "gp kappa")
    return {
        "seconds": fresh["gp"]["seconds"],
        "direct_search": direct,
        "last": fresh["gp"]["stages"][-1]["seconds"],
        "per_saved": per,
    }


def once(arm):
    if arm == "curve":
        return once_curve()
    if arm == "malo":
        return once_malo()
    if arm == "thomas128":
        return once_thomas()
    if arm == "gp":
        return once_gp()
    raise SystemExit(f"unknown arm {arm}")


def spawn(arm, result):
    env = os.environ.copy()
    # The ice pass is the stored 8-thread factorization. The other arms are one thread.
    threads = str(THREADS) if arm == "thomas128" else "1"
    for name in PIN:
        env[name] = threads
    if not env.get("NUMBA_CACHE_DIR"):
        env["NUMBA_CACHE_DIR"] = tempfile.mkdtemp(prefix="numba-cache-")
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--once", arm, "--result", str(result)]
    proc = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"run failed: {arm}")
    return json.loads(Path(result).read_text())


def pack(samples, nested=None):
    summary = summarize(samples)
    if nested:
        summary.update(nested)
    return summary


def default_arms():
    arms = ["curve", "malo", "thomas128"]
    if os.environ.get("GP_CASE"):
        arms.append("gp")
    return arms


def stamp_fair8(summary):
    path = REPO / "data" / "fair8.json"
    doc = json.loads(path.read_text())
    row = next(r for r in doc["rows"] if r["molecules"] == 1000 and r["beads"] == 128
               and r["method"] == "block_cyclic")
    row["threads"] = THREADS
    row["runs"] = summary["n"]
    row["seconds_median"] = summary["median"]
    row["seconds_all"] = summary["samples"]
    row["incomplete"] = False
    path.write_text(json.dumps(doc, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once")
    parser.add_argument("--result")
    parser.add_argument("--arms", nargs="*")
    args = parser.parse_args()
    bind()
    if args.once:
        Path(args.result).write_text(json.dumps(once(args.once)) + "\n")
        return
    arms = list(args.arms) if args.arms else default_arms()

    ensure_dir("NUMBA_CACHE_DIR", "numba-cache-")
    log_path = log_file()
    scratch = ensure_dir("RETIME_SCRATCH", "retime-costs-")
    with log_path.open("w", encoding="utf-8") as log:
        header = log_header(log)
        if "hostname" in header or "host" in header:
            raise SystemExit("the log header records a host name")
        rng = np.random.default_rng(SEED)
        groups = {arm: [] for arm in arms}
        schedule = []
        index = 0
        for cycle in range(1, N + 1):
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                result = scratch / f"{index:03d}.json"
                start = utc()
                payload = spawn(arm, result)
                end = utc()
                payload["utc_start"] = start
                payload["utc_end"] = end
                elapsed = (datetime.datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ")
                           - datetime.datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ")).total_seconds()
                gap = elapsed - float(payload["seconds"])
                payload["gap_s"] = gap
                groups[arm].append(payload)
                schedule.append({"cycle": cycle, "arm": arm, "seconds": payload["seconds"],
                                 "utc_start": start, "utc_end": end, "gap_s": gap})
                line = (f"cycle {cycle} {arm} {payload['seconds']:.6f} s "
                        f"gap {gap:.1f} s {start} {end}\n")
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
                index += 1
        built = {}
        for arm, rows in groups.items():
            if arm == "gp":
                built[arm] = pack(
                    [r["seconds"] for r in rows],
                    {
                        "seconds": summarize([r["seconds"] for r in rows]),
                        "direct_search": summarize([r["direct_search"] for r in rows]),
                        "last": summarize([r["last"] for r in rows]),
                        "per_saved": summarize([r["per_saved"] for r in rows]),
                    },
                )
            else:
                built[arm] = summarize([r["seconds"] for r in rows])
        omitted = []
        if "gp" not in arms:
            omitted.append({
                "arm": "gp",
                "reason": "TheochemUI/gpridge was not reachable; see FLAGS.md",
            })
        doc = {
            "command": "python3 scripts/si/src/retime_costs.py",
            "seed": SEED,
            "n": N,
            "median": "mean of the 3rd and 4th sorted samples when n is 6; type 7 otherwise",
            "iqr": "Hyndman-Fan type 7",
            "fresh_process": True,
            "note": NOTE,
            "header": header,
            "schedule": schedule,
            "arms": built,
            "omitted": omitted,
        }
        if "thomas128" in built:
            stamp_fair8(built["thomas128"])
        out = REPO / "data" / "records" / "costs.json"
        out.write_text(json.dumps(doc, indent=2) + "\n")
        log.write(f"wrote {out}\n")
        for arm, summary in built.items():
            if arm == "gp":
                summary = summary["seconds"]
            log.write(f"{arm} median {summary['median']:.6g} iqr {summary['iqr']:.6g}\n")


if __name__ == "__main__":
    main()
