#!/usr/bin/env python3
"""Bench-f nichols runner. total_steps is 200. Wall budget is 10 h."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import bench_presub11 as presub

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
ARMS = ("spectral", "ipi")
CYCLES = 6
CORE = 0
IPI_COMMIT = "1d7a041554e5c069d8c1e5b68c06b90e45db7af6"
START_FACTOR = 16
MAX_FACTOR = 2048
MAX_FORCES = 1_000_000
BENCH_B_STEPS = 20
TOTAL_STEPS = 200
WALL_BUDGET_S = 10 * 60 * 60
PARENT_GRACE_S = 180
LN_KAPPA_BAR = 1e-4
# 150 K judge reference. It is not an independent referee value.
REF_LN_KAPPA = 11.450226187272166
TEMPERATURE = 150.0
TEMPERATURE_STR = "150"
OLD_STEPS = "  <total_steps> 20 </total_steps>"
NEW_STEPS = "  <total_steps> 200 </total_steps>"
STEP_RE = re.compile(r"Instanton optimization STEP\s+(\d+)")
WRAPPER = """\
import os
import pathlib
import runpy
import sys

def rss_kib():
    try:
        text = pathlib.Path("/proc/self/status").read_text(
            encoding="ascii"
        )
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1])
    return None

dest = os.environ.get("IPI_SERVER_RSS", "")
if dest:
    val = rss_kib()
    if val is not None:
        pathlib.Path(dest).write_text(
            str(val) + "\\n", encoding="ascii", newline="\\n"
        )
script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
"""


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipi-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--samples-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--core", type=int, default=CORE)
    parser.add_argument("--cycles", type=int, default=CYCLES)
    parser.add_argument("--once", choices=ARMS)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--run-id", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.cycles != CYCLES:
        parser.error("protocol n is 6")
    if args.core != CORE:
        parser.error("protocol core is 0")
    if (args.once is None) != (args.result is None):
        parser.error("--once and --result must be supplied together")
    return args


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pin(core):
    os.sched_setaffinity(0, {core})
    for key in THREAD_KEYS:
        os.environ[key] = "1"


def git_commit(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def note_tree_change(header_sha, tree_sha, when):
    if tree_sha == header_sha:
        return None
    return {
        "record_type": "CORRECTED",
        "date": when,
        "spectral_instanton_sha": tree_sha,
        "note": (
            "The tree commit differs from the campaign-start pin."
        ),
    }


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def reference_150():
    return presub.reference(TEMPERATURE_STR)


def judge(ln_kappa):
    err = None if ln_kappa is None else float(ln_kappa - REF_LN_KAPPA)
    return {
        "reference_ln_kappa": REF_LN_KAPPA,
        "ln_kappa_error": err,
        "meets_bar": err is not None and abs(err) <= LN_KAPPA_BAR,
    }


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
            np.column_stack([np.ones_like(x2), x2, x2**2]),
            values,
            rcond=None,
        )
        quartic = float(quartic_fit[0])
    return float(quadratic[0]), quartic


def on_own_bar(ln_kappa, quadratic, quartic):
    if abs(ln_kappa - quadratic) < LN_KAPPA_BAR:
        return "p2"
    if quartic is not None and abs(ln_kappa - quartic) < LN_KAPPA_BAR:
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


def only_steps_differ(before, after):
    left = before.splitlines()
    right = after.splitlines()
    if len(left) != len(right):
        raise RuntimeError("input line count changed")
    diffs = [(a, b) for a, b in zip(left, right) if a != b]
    if diffs != [(OLD_STEPS, NEW_STEPS)]:
        raise RuntimeError("input differs by more than total_steps")


def raise_steps(text):
    if text.count(OLD_STEPS) != 1:
        raise RuntimeError("bench-b input has no single 20-step cap")
    updated = text.replace(OLD_STEPS, NEW_STEPS, 1)
    only_steps_differ(text, updated)
    return updated


def load_ipi(ipi_root):
    os.environ["IPI"] = str(ipi_root)
    sys.path.insert(0, str(SRC))
    import run_ipi_cbe as ipi

    if not hasattr(ipi, "IPI_KB"):
        ipi.IPI_KB = ipi.KB
    if float(ipi.KB) != float(ipi.IPI_KB):
        raise RuntimeError("bench-b temperature scale is not 1")
    return ipi


def bench_b_xml(ipi, nbeads, prefix, initial):
    sys.path.insert(0, str(SRC))
    import bench_presub11 as bench

    return bench.continued_xml(TEMPERATURE, nbeads, prefix, initial)


def read_proc_status(pid):
    out = {}
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except OSError:
        return out
    for line in text.splitlines():
        if line.startswith(("RssAnon:", "VmHWM:")):
            key, rest = line.split(":", 1)
            out[key] = int(rest.strip().split()[0])
    return out


def read_kib_file(path):
    if not path.is_file():
        return None
    text = path.read_text(encoding="ascii").strip()
    if not text:
        return None
    return int(text)


class RssTrack:
    def __init__(self):
        self.first = None
        self.peak = None
        self.samples = 0

    def add(self, pid):
        status = read_proc_status(pid)
        if "RssAnon" not in status:
            return
        value = status["RssAnon"]
        self.samples += 1
        if self.first is None:
            self.first = value
        if self.peak is None or value > self.peak:
            self.peak = value


def cgroup_dir():
    try:
        text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        rel = text.strip().split(":", 2)[2].lstrip("/")
        path = Path("/sys/fs/cgroup") / rel
        if path.is_dir():
            return path
    except OSError:
        pass
    return Path("/sys/fs/cgroup")


def read_cgroup_events():
    vals = {}
    try:
        text = (cgroup_dir() / "memory.events").read_text(
            encoding="ascii"
        )
    except OSError:
        return vals
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            vals[parts[0]] = int(parts[1])
    return vals


def read_dmesg_lines():
    try:
        res = subprocess.run(
            ["dmesg", "-T"],
            text=True,
            capture_output=True,
            timeout=5,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout.splitlines()


def decode_exit(rc):
    if rc is None:
        return {
            "returncode": None,
            "exit_status": None,
            "terminating_signal": None,
            "terminating_signal_name": None,
        }
    if rc >= 0:
        return {
            "returncode": rc,
            "exit_status": rc,
            "terminating_signal": None,
            "terminating_signal_name": None,
        }
    sig = -rc
    try:
        name = signal.Signals(sig).name
    except ValueError:
        name = f"SIG{sig}"
    return {
        "returncode": rc,
        "exit_status": None,
        "terminating_signal": sig,
        "terminating_signal_name": name,
    }


def steps_used(text):
    """Count printed optimizer steps. i-PI numbers them from 0."""
    nums = [int(match.group(1)) for match in STEP_RE.finditer(text)]
    if not nums:
        return 0
    return len(nums)


def force_count(path):
    if not path.is_file():
        return 0
    text = path.read_text(encoding="ascii").strip()
    if not text:
        return 0
    return int(text)


def child_env(ipi_root):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ipi_root) + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    for key in THREAD_KEYS:
        env[key] = "1"
    return env


def rss_fields(track, in_process):
    source = "in_process" if in_process is not None else "proc_status"
    after = in_process if in_process is not None else track.first
    peak = track.peak
    if after is not None and (peak is None or after > peak):
        peak = after
    return {
        "rss_anon_after_exec_kib": after,
        "rss_anon_after_exec_source": (
            source if after is not None else None
        ),
        "peak_rss_anon_kib": peak,
        "rss_samples": track.samples,
    }


def run_one_monitored(directory, prefix, deadline, ipi_root):
    sys.path.insert(0, str(SRC))
    import run_ipi_cbe as ipi

    directory = Path(directory).resolve()
    env = child_env(ipi_root)
    server_rss = directory / "server.rss"
    driver_rss = directory / "driver.rss"
    count_path = directory / "force.count"
    env["IPI_SERVER_RSS"] = str(server_rss)
    env["IPI_DRIVER_RSS"] = str(driver_rss)
    env["IPI_FORCE_COUNT"] = str(count_path)
    wrapper = directory / "rss_wrap.py"
    wrapper.write_text(WRAPPER, encoding="utf-8", newline="\n")
    stale = Path(ipi.SOCKET_PREFIX + prefix)
    if stale.is_socket() and not ipi.listening(prefix):
        stale.unlink()
    dmesg_before = read_dmesg_lines()
    cg_before = read_cgroup_events()
    ipi_log = (directory / "ipi.out").open(
        "w", encoding="utf-8", newline="\n"
    )
    drv_log = (directory / "driver.out").open(
        "w", encoding="utf-8", newline="\n"
    )
    srv_track = RssTrack()
    drv_track = RssTrack()
    t0 = time.perf_counter()
    srv_proc = subprocess.Popen(
        [sys.executable, str(wrapper), str(ipi.IPI), "input.xml"],
        cwd=directory,
        env=env,
        stdout=ipi_log,
        stderr=subprocess.STDOUT,
    )
    srv_track.add(srv_proc.pid)
    while srv_proc.poll() is None and not ipi.listening(prefix):
        if time.perf_counter() >= deadline:
            break
        srv_track.add(srv_proc.pid)
        time.sleep(0.05)
    drv_proc = None
    if srv_proc.poll() is None and ipi.listening(prefix):
        if time.perf_counter() < deadline:
            drv_proc = subprocess.Popen(
                [str(ipi.DRIVER), "-u", "-a", prefix, "-m", "ch4hcbe"],
                cwd=directory,
                env=env,
                stdout=drv_log,
                stderr=subprocess.STDOUT,
            )
            drv_track.add(drv_proc.pid)
    wall_hit = False
    srv_dead_at = None
    while srv_proc.poll() is None or (
        drv_proc is not None and drv_proc.poll() is None
    ):
        if time.perf_counter() >= deadline:
            wall_hit = True
            if srv_proc.poll() is None:
                srv_proc.terminate()
            if drv_proc is not None and drv_proc.poll() is None:
                drv_proc.terminate()
            kill_at = time.perf_counter() + 5
            while time.perf_counter() < kill_at and (
                srv_proc.poll() is None
                or (drv_proc is not None and drv_proc.poll() is None)
            ):
                srv_track.add(srv_proc.pid)
                if drv_proc is not None:
                    drv_track.add(drv_proc.pid)
                time.sleep(0.05)
            if srv_proc.poll() is None:
                srv_proc.kill()
            if drv_proc is not None and drv_proc.poll() is None:
                drv_proc.kill()
            break
        if srv_proc.poll() is None:
            srv_track.add(srv_proc.pid)
        if drv_proc is not None and drv_proc.poll() is None:
            drv_track.add(drv_proc.pid)
        if (
            drv_proc is not None
            and drv_proc.poll() is not None
            and drv_proc.returncode != 0
            and srv_proc.poll() is None
        ):
            srv_proc.terminate()
        if (
            srv_proc.poll() is not None
            and drv_proc is not None
            and drv_proc.poll() is None
        ):
            if srv_dead_at is None:
                srv_dead_at = time.perf_counter()
            elif time.perf_counter() - srv_dead_at > 2.0:
                drv_proc.terminate()
        time.sleep(0.25)
    srv_rc = srv_proc.wait()
    drv_rc = drv_proc.wait() if drv_proc is not None else None
    seconds = time.perf_counter() - t0
    ipi_log.close()
    drv_log.close()
    cg_after = read_cgroup_events()
    cg_delta = {
        key: cg_after.get(key, 0) - cg_before.get(key, 0)
        for key in ("oom", "oom_kill", "oom_group_kill", "high", "max")
        if key in cg_after or key in cg_before
    }
    dmesg_after = read_dmesg_lines()
    fresh = []
    if dmesg_before is not None and dmesg_after is not None:
        fresh = dmesg_after[len(dmesg_before) :]
    oom = presub.dmesg_oom_fields(fresh)
    ipi_text = (directory / "ipi.out").read_text(errors="replace")
    drv_text = (directory / "driver.out").read_text(errors="replace")
    srv_exit = decode_exit(srv_rc)
    srv_exit.update(rss_fields(srv_track, read_kib_file(server_rss)))
    drv_exit = decode_exit(drv_rc)
    drv_exit.update(rss_fields(drv_track, read_kib_file(driver_rss)))
    marker = srv_rc == 0 and (
        "We are going to compute the final hessian" in ipi_text
        or "FINAL" in ipi_text
    )
    oom_hit = (not wall_hit) and (
        srv_exit["terminating_signal"] == signal.SIGKILL
        or drv_exit["terminating_signal"] == signal.SIGKILL
        or cg_delta.get("oom_kill", 0) > 0
        or cg_delta.get("oom", 0) > 0
        or oom["dmesg_oom_count"] > 0
        or "MemoryError" in ipi_text
    )
    if wall_hit:
        rung_stop = "wall_budget"
    elif oom_hit:
        rung_stop = "oom"
    elif srv_rc not in (0, None) or (
        drv_rc is not None and drv_rc not in (0, None)
    ):
        rung_stop = "process_error"
    else:
        rung_stop = None
    return {
        "seconds": seconds,
        "steps_used": steps_used(ipi_text),
        "converged_marker": marker,
        "server": srv_exit,
        "driver": drv_exit,
        "cgroup_events_delta": cg_delta,
        "dmesg_oom_count": oom["dmesg_oom_count"],
        "dmesg_oom_killed": oom["dmesg_oom_killed"],
        "dmesg_readable": dmesg_after is not None,
        "rung_stop": rung_stop,
        "driver_broken_pipe": (
            "broken" in drv_text.lower()
            or "eof" in drv_text.lower()
            or "reset" in drv_text.lower()
        ),
    }


def blank_exit():
    row = decode_exit(None)
    row.update(
        {
            "rss_anon_after_exec_kib": None,
            "rss_anon_after_exec_source": None,
            "peak_rss_anon_kib": None,
            "rss_samples": 0,
        }
    )
    return row


def run_rung(
    work, nbeads, previous, factor, run_id, deadline, ipi_root
):
    import numpy as np

    ipi = load_ipi(ipi_root)
    from ipi.utils.tools.instanton_interpolation import (
        interpolate_instanton,
    )

    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tag = f"f150r{run_id}n{nbeads}p{os.getpid()}"
    prefix = "protocol"
    bench = bench_b_xml(ipi, nbeads, prefix, previous is None)
    text = raise_steps(bench)
    real = text.replace(
        f"<address> {prefix} </address>",
        f"<address> {tag} </address>",
        1,
    ).replace(f"prefix='{prefix}'", f"prefix='{tag}'", 1)
    if previous is None:
        saddle = np.load(ipi.SADDLE)
        ipi.write_ts(work, saddle["x"], saddle["h"])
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
        geom = work / "new_instanton.xyz"
        hess = work / "new_hessian.dat"
        if not geom.exists() or not hess.exists():
            row = {
                "factor": factor,
                "half_beads": nbeads,
                "full_beads": 2 * nbeads,
                "steps_used": 0,
                "steps_cap": TOTAL_STEPS,
                "forces": 0,
                "wall_s": 0.0,
                "ln_kappa": None,
                "optimization_converged": False,
                "rung_stop": "interpolation_failed",
                "server": blank_exit(),
                "driver": blank_exit(),
                "cgroup_events_delta": {},
                "dmesg_oom_count": 0,
                "dmesg_oom_killed": [],
            }
            atomic_write_text(
                work / "rung.json", json.dumps(row) + "\n"
            )
            return row, None
        geom.replace(work / "init.xyz")
        hess.replace(work / "hessian.dat")
    (work / "input.xml").write_text(
        real, encoding="utf-8", newline="\n"
    )
    info = run_one_monitored(work, tag, deadline, ipi_root)
    restart = work / "RESTART"
    converged = bool(info["converged_marker"]) and restart.exists()
    ln_kappa = None
    if converged:
        try:
            ln_kappa = float(ipi.score(work, TEMPERATURE)["log_kappa"])
        except Exception:
            converged = False
    if info["steps_used"] >= TOTAL_STEPS and not converged:
        capped = True
    else:
        capped = False
    row = {
        "factor": factor,
        "half_beads": nbeads,
        "full_beads": 2 * nbeads,
        "steps_used": info["steps_used"],
        "steps_cap": TOTAL_STEPS,
        "hit_step_cap": capped,
        "forces": force_count(work / "force.count"),
        "wall_s": float(info["seconds"]),
        "ln_kappa": ln_kappa,
        "optimization_converged": converged,
        "rung_stop": info["rung_stop"],
        "server": info["server"],
        "driver": info["driver"],
        "cgroup_events_delta": info["cgroup_events_delta"],
        "dmesg_oom_count": info["dmesg_oom_count"],
        "dmesg_oom_killed": info["dmesg_oom_killed"],
        "dmesg_readable": info["dmesg_readable"],
        "driver_broken_pipe": info["driver_broken_pipe"],
    }
    atomic_write_text(work / "rung.json", json.dumps(row) + "\n")
    print(
        f"rung factor {factor} steps {row['steps_used']} "
        f"conv {str(converged).lower()} wall {row['wall_s']:.3f} "
        f"stop {row['rung_stop']}",
        flush=True,
    )
    return row, (restart if converged else None)


def finish_ipi(rows, total_forces, stop_reason):
    quadratic, quartic, model, reached = fit_status(rows)
    if model == "p2":
        reported = quadratic
    elif model == "p4":
        reported = quartic
    else:
        reported = quartic if quartic is not None else quadratic
    result = {
        "converged_ln_kappa": reported,
        "optimization_converged": bool(rows)
        and all(row["optimization_converged"] for row in rows),
        "ladder_meets_own_bar": model is not None,
        "ladder_model": model,
        "ladder_reached_full_beads": reached,
        "ladder_stop_reason": stop_reason,
        "ladder_total_forces": total_forces,
        "quadratic_limit": quadratic,
        "quartic_limit": quartic,
        "wall_budget_s": WALL_BUDGET_S,
        "steps_cap": TOTAL_STEPS,
        "ladder": rows,
    }
    result.update(judge(reported))
    if model is None:
        result["meets_bar"] = False
    return result


def once_ipi(ipi_root, scratch, run_id):
    t0 = time.perf_counter()
    deadline = t0 + WALL_BUDGET_S
    rows = []
    previous = None
    total_forces = 0
    factor = START_FACTOR
    stop_reason = None
    while factor <= MAX_FACTOR and total_forces < MAX_FORCES:
        if time.perf_counter() >= deadline:
            stop_reason = "wall_budget"
            break
        nbeads = max(2, int(round(factor * 300.0 / TEMPERATURE)))
        work = scratch / f"run-{run_id:03d}" / f"n{nbeads}"
        row, restart = run_rung(
            work, nbeads, previous, factor, run_id, deadline, ipi_root
        )
        rows.append(row)
        total_forces += row["forces"]
        if row["rung_stop"] == "wall_budget":
            stop_reason = "wall_budget"
            break
        if row["rung_stop"] == "oom":
            stop_reason = "oom"
            break
        if restart is not None:
            previous = restart
        _quadratic, _quartic, model, _reached = fit_status(rows)
        if model is not None:
            stop_reason = "own_bar"
            break
        if total_forces >= MAX_FORCES:
            stop_reason = "force_cap"
            break
        factor *= 2
    if stop_reason is None:
        stop_reason = "factor_cap"
    return finish_ipi(rows, total_forces, stop_reason)


def once_spectral():
    sys.path.insert(0, str(SRC))
    import bench_cbe_fast as bench

    _coeff, _path, record = bench.run(TEMPERATURE)
    ln_kappa = float(record["score"]["log_kappa"])
    result = {
        "converged_ln_kappa": ln_kappa,
        "optimization_converged": True,
        "cosine_modes": int(record["cosine_modes"]),
        "hill_modes": int(record["score"]["modes"]),
        "ladder_stop_reason": None,
        "wall_budget_s": WALL_BUDGET_S,
        "steps_cap": None,
    }
    result.update(judge(ln_kappa))
    return result


def run_once(args):
    pin(args.core)
    if args.once == "spectral":
        payload = once_spectral()
    else:
        payload = once_ipi(args.ipi_root, args.scratch, args.run_id)
    atomic_write_text(args.result, json.dumps(payload) + "\n")


def schedule(cycles):
    plan = []
    for cycle in range(1, cycles + 1):
        arms = ARMS if cycle % 2 else tuple(reversed(ARMS))
        for arm in arms:
            plan.append(
                {
                    "cycle": cycle,
                    "temperature": TEMPERATURE_STR,
                    "arm": arm,
                }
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


def vm_memory_note():
    meminfo = {}
    raw = Path("/proc/meminfo").read_text(encoding="ascii")
    for line in raw.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meminfo[key] = int(value.strip().split()[0])
    cg_max = None
    try:
        text = (cgroup_dir() / "memory.max").read_text(encoding="ascii")
        text = text.strip()
        cg_max = None if text == "max" else int(text)
    except OSError:
        pass
    return {
        "memtotal_kib": meminfo["MemTotal"],
        "memtotal_gib": round(meminfo["MemTotal"] / (1024 * 1024), 2),
        "cgroup_memory_max_bytes": cg_max,
        "swap_total_kib": meminfo.get("SwapTotal", 0),
        "nproc": os.cpu_count(),
    }


def campaign_header(ipi_root, core, cycles):
    sys.path.insert(0, str(SRC))
    import numpy
    import scipy

    model = cpu_model()
    memory = memory_kib()
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(
        encoding="ascii"
    ).strip()
    identity = hashlib.sha256(
        f"{model}\0{memory}\0{boot_id}".encode("utf-8")
    ).hexdigest()
    ipi = load_ipi(ipi_root)
    canonical = raise_steps(bench_b_xml(ipi, 32, "protocol", True))
    return {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-f-nichols",
        "arm_label": "nichols, converged",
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
        "vm_memory_note": vm_memory_note(),
        "compiler": {
            "python": f"Python {platform.python_version()}",
            "gfortran": subprocess.check_output(
                ["gfortran", "--version"], text=True
            ).splitlines()[0],
            "driver_flags": "-g -O3",
        },
        "libraries": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "ipi": {
            "version": ipi_version(ipi_root),
            "commit": git_commit(ipi_root),
        },
        "initial_input_sha256": hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest(),
        "spectral_instanton_sha": git_commit(REPO),
        "samples_per_arm": cycles,
        "ln_kappa_bar": LN_KAPPA_BAR,
        "reference_ln_kappa": REF_LN_KAPPA,
        "total_steps": TOTAL_STEPS,
        "wall_budget_s": WALL_BUDGET_S,
        "thread_setting": {key: "1" for key in THREAD_KEYS},
        "affinity": [core],
        "ladder_protocol": {
            "start_factor": START_FACTOR,
            "maximum_factor": MAX_FACTOR,
            "maximum_force_requests": MAX_FORCES,
            "half_beads": "factor * 300 / temperature",
            "stop": (
                "first rung within the bar of the p2 or p4 intercept"
            ),
        },
    }


def log_manifest(scratch):
    rows = []
    for path in sorted(scratch.rglob("*")):
        if path.name not in {"ipi.out", "driver.out"}:
            continue
        rel = path.relative_to(scratch).as_posix()
        rows.append({"name": rel, "sha256": sha256_file(path)})
    return rows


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
        "--cycles",
        str(args.cycles),
        "--once",
        step["arm"],
        "--result",
        str(result),
        "--run-id",
        str(index),
    ]
    started_at = now()
    t0 = time.perf_counter()
    err_path = args.scratch / "results" / f"{index:03d}.err"
    err_path.parent.mkdir(parents=True, exist_ok=True)
    err_handle = err_path.open("w", encoding="utf-8", newline="\n")
    proc = subprocess.Popen(
        command,
        cwd=REPO,
        stdout=None,
        stderr=err_handle,
    )
    track = RssTrack()
    track.add(proc.pid)
    deadline = t0 + WALL_BUDGET_S + PARENT_GRACE_S
    killed = False
    while proc.poll() is None:
        track.add(proc.pid)
        if time.perf_counter() >= deadline:
            killed = True
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            break
        time.sleep(0.25)
    if proc.poll() is None:
        proc.wait()
    err_handle.close()
    wall = time.perf_counter() - t0
    ended_at = now()
    if result.is_file():
        payload = json.loads(result.read_text(encoding="utf-8"))
    elif killed:
        payload = recovered_payload(args.scratch, index, step["arm"])
    else:
        raise SystemExit(f"sample failed rc={proc.returncode}")
    outer = decode_exit(proc.returncode)
    outer.update(rss_fields(track, None))
    record = {
        "record_type": "sample",
        "run_order_index": index,
        "cycle": step["cycle"],
        "arm": step["arm"],
        "temperature_K": int(step["temperature"]),
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_s": wall,
        "converged_ln_kappa": payload.get("converged_ln_kappa"),
        "bar_verdict": (
            "meets" if payload.get("meets_bar") else "misses"
        ),
        "meets_bar": bool(payload.get("meets_bar")),
        "outer_process": outer,
        "outer_killed_for_budget": killed,
        "thread_setting": {key: "1" for key in THREAD_KEYS},
        "affinity": [args.core],
    }
    for key, value in payload.items():
        if key not in record:
            record[key] = value
    return record


def recovered_payload(scratch, index, arm):
    if arm != "ipi":
        result = {
            "converged_ln_kappa": None,
            "optimization_converged": False,
            "ladder_stop_reason": "wall_budget",
            "ladder": [],
        }
        result.update(judge(None))
        return result
    run_dir = scratch / f"run-{index:03d}"
    rows = []
    if run_dir.is_dir():
        for path in sorted(run_dir.glob("*/rung.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    total = sum(row.get("forces", 0) for row in rows)
    return finish_ipi(rows, total, "wall_budget")


def require_reference():
    got = float(reference_150()["log_kappa"])
    if got != REF_LN_KAPPA:
        raise SystemExit("reference ln kappa moved")


def require_ipi(ipi_root):
    if git_commit(ipi_root) != IPI_COMMIT:
        raise SystemExit(f"i-PI must be at {IPI_COMMIT}")
    if ipi_version(ipi_root) != "3.3.1":
        raise SystemExit("i-PI must report version 3.3.1")
    driver = ipi_root / "drivers" / "f90" / "driver.x"
    if not driver.is_file():
        raise SystemExit("the i-PI Fortran driver is not built")
    ipi = load_ipi(ipi_root)
    text = raise_steps(bench_b_xml(ipi, 32, "protocol", True))
    if f"<total_steps> {TOTAL_STEPS} </total_steps>" not in text:
        raise SystemExit("total_steps was not raised")
    if "<opt> nichols" not in text:
        raise SystemExit("optimizer is not nichols")


def write_outputs(args, records):
    sys.path.insert(0, str(SRC))
    import analyze_presub11_f as az

    summary = az.build_summary(records, log_manifest(args.scratch))
    atomic_write_text(
        args.summary_output, json.dumps(summary, indent=2) + "\n"
    )
    base = args.summary_output.name
    suffix = "-summary.json"
    if not base.endswith(suffix):
        raise RuntimeError("summary output must end in -summary.json")
    root = args.summary_output.with_name(base[: -len(suffix)])
    atomic_write_text(
        root.with_name(root.name + "-rungs.csv"),
        az.rungs_csv(summary),
    )
    atomic_write_text(
        root.with_name(root.name + "-runs.csv"),
        az.runs_csv(summary),
    )
    atomic_write_text(
        root.with_name(root.name + "-report.md"),
        az.render_report(summary),
    )


def main():
    args = arguments()
    args.ipi_root = args.ipi_root.resolve()
    args.scratch = args.scratch.resolve()
    args.samples_output = args.samples_output.resolve()
    args.summary_output = args.summary_output.resolve()
    if args.once:
        run_once(args)
        return
    sys.path.insert(0, str(SRC))
    import analyze_presub11_f as az

    require_reference()
    require_ipi(args.ipi_root)
    audit = az.bench_b_audit()
    if (
        audit["runs"] != 6
        or audit["rungs"] != 48
        or audit["converged"] != 0
    ):
        raise SystemExit("bench-b 150 K rung check is not 0/48")
    pin(args.core)
    args.scratch.mkdir(parents=True, exist_ok=True)
    done = []
    if args.resume and args.samples_output.is_file():
        raw = args.samples_output.read_text(encoding="utf-8")
        for line in raw.splitlines():
            if line.strip():
                done.append(json.loads(line))
        if not done or done[0].get("record_type") != "campaign_header":
            raise SystemExit("resume file has no campaign header")
        records = done
        change = note_tree_change(
            done[0].get("spectral_instanton_sha"),
            git_commit(REPO),
            now()[:10],
        )
        if change is not None:
            records.append(change)
            append_jsonl(args.samples_output, change)
        start = sum(
            1
            for row in done
            if row.get("record_type") == "sample"
        )
    else:
        header = campaign_header(args.ipi_root, args.core, args.cycles)
        records = [header]
        atomic_write_text(
            args.samples_output, json.dumps(header) + "\n"
        )
        start = 0
    plan = schedule(args.cycles)
    for index, step in enumerate(plan, start=1):
        if index <= start:
            continue
        record = spawn(args, step, index)
        records.append(record)
        append_jsonl(args.samples_output, record)
        print(
            f"{index:02d} c{step['cycle']} {step['arm']} "
            f"{record['wall_s']:.6f} s {record['bar_verdict']}",
            flush=True,
        )
    write_outputs(args, records)


if __name__ == "__main__":
    main()
