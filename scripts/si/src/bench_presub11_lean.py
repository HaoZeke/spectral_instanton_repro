#!/usr/bin/env python3
"""Benchmark runner for presub11-bench-d-ipi-lean (150 K)."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from bench_presub11 import LN_KAPPA_BAR, dmesg_oom_fields  # noqa: E402
CONFIG_DIR = (
    REPO / "data" / "records" / "presub11-bench-d-ipi-lean-config"
)
THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
TEMPERATURE_STR = "150"
TEMPERATURE_VAL = 150.0
ARMS = ("spectral", "ipi")
DEFAULT_CYCLES = 6
IPI_COMMIT = "1d7a041554e5c069d8c1e5b68c06b90e45db7af6"
START_FACTOR = 16
MAX_FACTOR = 2048
MAX_FORCES = 1_000_000
IPI_STEPS = 20
PROC_POLL_S = 0.25


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--ipi-root", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--samples-output", type=Path, required=True)
    p.add_argument("--summary-output", type=Path, required=True)
    p.add_argument("--core", type=int, required=True)
    p.add_argument("--cycles", type=int, default=DEFAULT_CYCLES)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--once", choices=ARMS)
    p.add_argument("--result", type=Path)
    p.add_argument("--run-id", type=int, default=0)
    args = p.parse_args()
    if args.cycles < 6:
        p.error("--cycles must be >= 6")
    if (args.once is None) != (args.result is None):
        p.error("--once and --result must be supplied together")
    return args


def atomic_write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def pin(core):
    os.sched_setaffinity(0, {core})
    for key in THREAD_KEYS:
        os.environ[key] = "1"


def git_commit(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )


def reference_150():
    sys.path.insert(0, str(SRC))
    # The presub11 records were judged against the even-power extrapolation
    # at the 1e-4 bar of that benchmark; keep that target for them.
    from references import cbe_extrapolation_check

    return cbe_extrapolation_check()[TEMPERATURE_STR]


def judge(ln_kappa, ladder_converged=True):
    target = float(reference_150()["log_kappa"])
    err = None if ln_kappa is None else float(ln_kappa - target)
    return {
        "reference_ln_kappa": target,
        "ln_kappa_error": err,
        "meets_bar": (
            bool(ladder_converged)
            and err is not None
            and abs(err) <= LN_KAPPA_BAR
        ),
    }


def read_proc_status(pid):
    out = {}
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except OSError:
        return out
    for line in text.splitlines():
        if line.startswith(("RssAnon:", "VmHWM:")):
            key, rest = line.split(":", 1)
            val = rest.strip().split()[0]
            out[key] = int(val)
    return out


def cgroup_dir():
    try:
        cg = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        rel = cg.strip().split(":", 2)[2].lstrip("/")
        d = Path("/sys/fs/cgroup") / rel
        if d.is_dir():
            return d
    except OSError:
        pass
    return Path("/sys/fs/cgroup")


def read_cgroup_events():
    ev_path = cgroup_dir() / "memory.events"
    vals = {}
    try:
        for line in ev_path.read_text(encoding="ascii").splitlines():
            parts = line.split()
            if len(parts) == 2:
                vals[parts[0]] = int(parts[1])
    except OSError:
        pass
    return vals


def read_vm_memory_note():
    meminfo = {}
    raw_mem = Path("/proc/meminfo").read_text(encoding="ascii")
    for line in raw_mem.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meminfo[k] = int(v.strip().split()[0])
    mem_kib = meminfo["MemTotal"]
    swap_kib = meminfo.get("SwapTotal", 0)
    cg_max = None
    try:
        raw = (cgroup_dir() / "memory.max").read_text(
            encoding="ascii"
        ).strip()
        cg_max = None if raw == "max" else int(raw)
    except OSError:
        pass
    return {
        "memtotal_kib": mem_kib,
        "memtotal_gib": round(mem_kib / (1024 * 1024), 2),
        "cgroup_memory_max_bytes": cg_max,
        "cgroup_memory_max_gib": (
            None if cg_max is None else round(cg_max / (1024**3), 2)
        ),
        "swap_total_kib": swap_kib,
        "nproc": os.cpu_count(),
    }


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
        if res.returncode != 0:
            return None
        return res.stdout.splitlines()
    except (OSError, UnicodeError):
        return None


def decode_exit(rc):
    if rc is None:
        return {"returncode": None, "exit_status": None,
                "terminating_signal": None,
                "terminating_signal_name": None}
    if rc >= 0:
        return {"returncode": rc, "exit_status": rc,
                "terminating_signal": None,
                "terminating_signal_name": None}
    sig = -rc
    try:
        name = signal.Signals(sig).name
    except ValueError:
        name = f"SIG{sig}"
    return {"returncode": rc, "exit_status": None,
            "terminating_signal": sig,
            "terminating_signal_name": name}


def lean_xml(nbeads, prefix, initial):
    name = "initial.xml" if initial else "continuation.xml"
    tmpl = (CONFIG_DIR / name).read_text(encoding="utf-8")
    return tmpl.format(
        prefix=prefix,
        nbeads=nbeads,
        temperature=TEMPERATURE_VAL,
        hessian_cols=18 * nbeads,
    )


def force_count(path):
    if not path.exists():
        return 0
    return int(path.read_text(encoding="ascii").strip() or "0")


def run_one_monitored(directory, prefix, core):
    sys.path.insert(0, str(SRC))
    import run_ipi_cbe as ipi

    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(ipi.IPI_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    )
    for key in THREAD_KEYS:
        env[key] = "1"
    dmesg_before = read_dmesg_lines()
    cg_before = read_cgroup_events()
    ipi_log = (directory / "ipi.out").open("w", encoding="utf-8")
    drv_log = (directory / "driver.out").open("w", encoding="utf-8")
    srv_rss, srv_hwm, srv_samples = 0, 0, 0
    drv_rss, drv_hwm, drv_samples = 0, 0, 0

    def sample_srv(pid):
        nonlocal srv_rss, srv_hwm, srv_samples
        st = read_proc_status(pid)
        if st:
            srv_samples += 1
            srv_rss = max(srv_rss, st.get("RssAnon", 0))
            srv_hwm = max(srv_hwm, st.get("VmHWM", 0))

    def sample_drv(pid):
        nonlocal drv_rss, drv_hwm, drv_samples
        st = read_proc_status(pid)
        if st:
            drv_samples += 1
            drv_rss = max(drv_rss, st.get("RssAnon", 0))
            drv_hwm = max(drv_hwm, st.get("VmHWM", 0))

    t0 = time.perf_counter()
    srv_proc = subprocess.Popen(
        [sys.executable, str(ipi.IPI), "input.xml"],
        cwd=directory,
        env=env,
        stdout=ipi_log,
        stderr=subprocess.STDOUT,
    )
    while srv_proc.poll() is None and not ipi.listening(prefix):
        sample_srv(srv_proc.pid)
        time.sleep(0.05)
    drv_proc = None
    if srv_proc.poll() is None:
        drv_proc = subprocess.Popen(
            [str(ipi.DRIVER), "-u", "-a", prefix, "-m", "ch4hcbe"],
            cwd=directory,
            env=env,
            stdout=drv_log,
            stderr=subprocess.STDOUT,
        )
    srv_dead_at = None
    while srv_proc.poll() is None or (
        drv_proc is not None and drv_proc.poll() is None
    ):
        if srv_proc.poll() is None:
            sample_srv(srv_proc.pid)
        if drv_proc is not None and drv_proc.poll() is None:
            sample_drv(drv_proc.pid)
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
        time.sleep(PROC_POLL_S)
    srv_rc = srv_proc.wait()
    drv_rc = drv_proc.wait() if drv_proc is not None else None
    seconds = time.perf_counter() - t0
    ipi_log.close()
    drv_log.close()

    cg_after = read_cgroup_events()
    cg_delta = {
        k: cg_after.get(k, 0) - cg_before.get(k, 0)
        for k in ("oom", "oom_kill", "oom_group_kill", "high", "max")
        if k in cg_after or k in cg_before
    }
    dmesg_after = read_dmesg_lines()
    fresh = []
    if dmesg_before is not None and dmesg_after is not None:
        fresh = dmesg_after[len(dmesg_before):]
    oom = dmesg_oom_fields(fresh)

    ipi_text = (directory / "ipi.out").read_text(errors="replace")
    drv_text = (directory / "driver.out").read_text(errors="replace")
    srv_exit = decode_exit(srv_rc)
    srv_exit["peak_rss_anon_kib"] = srv_rss
    srv_exit["peak_vmhwm_kib"] = srv_hwm
    srv_exit["samples_taken"] = srv_samples

    drv_exit = decode_exit(drv_rc)
    drv_exit["peak_rss_anon_kib"] = drv_rss
    drv_exit["peak_vmhwm_kib"] = drv_hwm
    drv_exit["samples_taken"] = drv_samples

    converged_marker = (
        srv_rc == 0
        and drv_rc == 0
        and "We are going to compute the final hessian" in ipi_text
    )
    oom_hit = (
        srv_exit["terminating_signal"] == signal.SIGKILL.value
        or drv_exit["terminating_signal"] == signal.SIGKILL.value
        or cg_delta.get("oom_kill", 0) > 0
        or cg_delta.get("oom", 0) > 0
        or oom["dmesg_oom_count"] > 0
        or "MemoryError" in ipi_text
    )
    refusal = False
    refusal_reason = None
    if oom_hit:
        refusal = True
        refusal_reason = "oom_kill"
    elif srv_rc != 0 or (drv_rc is not None and drv_rc != 0):
        refusal = True
        refusal_reason = "process_error"

    return {
        "seconds": seconds,
        "converged_marker": converged_marker,
        "server": srv_exit,
        "driver": drv_exit,
        "cgroup_events_delta": cg_delta,
        "dmesg_oom_count": oom["dmesg_oom_count"],
        "dmesg_oom_killed": oom["dmesg_oom_killed"],
        "dmesg_readable": dmesg_after is not None,
        "journal_oom_lines": [],
        "journal_note": "journal files absent; dmesg + cgroup used",
        "refusal": refusal,
        "refusal_reason": refusal_reason,
        "driver_broken_pipe": (
            "broken" in drv_text.lower()
            or "eof" in drv_text.lower()
            or "reset" in drv_text.lower()
        ),
    }


def run_rung(work, nbeads, previous, factor, run_id, core):
    import numpy as np
    sys.path.insert(0, str(SRC))
    import run_ipi_cbe as ipi
    from ipi.utils.tools.instanton_interpolation import (
        interpolate_instanton,
    )

    work.mkdir(parents=True, exist_ok=True)
    tag = f"d150r{run_id}n{nbeads}p{os.getpid()}"
    count_path = work / "force.count"
    os.environ["IPI_FORCE_COUNT"] = str(count_path)
    if previous is None:
        saddle = np.load(ipi.SADDLE)
        ipi.write_ts(work, saddle["x"], saddle["h"])
        (work / "input.xml").write_text(
            lean_xml(nbeads, tag, True), encoding="utf-8"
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
        geom = work / "new_instanton.xyz"
        hess = work / "new_hessian.dat"
        if not geom.exists() or not hess.exists():
            return {
                "factor": factor,
                "half_beads": nbeads,
                "full_beads": 2 * nbeads,
                "forces": 0,
                "wall_s": 0.0,
                "ln_kappa": None,
                "optimization_converged": False,
                "refusal": True,
                "refusal_reason": "interpolation_failed",
                "server": decode_exit(None),
                "driver": decode_exit(None),
                "cgroup_events_delta": {},
                "dmesg_oom_count": 0,
                "dmesg_oom_killed": [],
            }, None
        geom.replace(work / "init.xyz")
        hess.replace(work / "hessian.dat")
        (work / "input.xml").write_text(
            lean_xml(nbeads, tag, False), encoding="utf-8"
        )
    info = run_one_monitored(work, tag, core)
    restart = work / "RESTART"
    converged = bool(info["converged_marker"]) and restart.exists()
    ln_kappa = None
    if converged:
        try:
            ln_kappa = float(
                ipi.score(work, TEMPERATURE_VAL)["log_kappa"]
            )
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
        "refusal": info["refusal"],
        "refusal_reason": info["refusal_reason"],
        "server": info["server"],
        "driver": info["driver"],
        "cgroup_events_delta": info["cgroup_events_delta"],
        "dmesg_oom_count": info["dmesg_oom_count"],
        "dmesg_oom_killed": info["dmesg_oom_killed"],
        "dmesg_readable": info["dmesg_readable"],
        "journal_note": info["journal_note"],
    }
    atomic_write_text(
        work / "rung-telemetry.json", json.dumps(row, indent=2) + "\n"
    )
    return row, (restart if converged else None)


def once_spectral():
    sys.path.insert(0, str(SRC))
    import bench_cbe_fast as bench

    _coeff, _path, record = bench.run(TEMPERATURE_VAL)
    ln_kappa = float(record["score"]["log_kappa"])
    result = {
        "converged_ln_kappa": ln_kappa,
        "optimization_converged": True,
        "cosine_modes": int(record["cosine_modes"]),
        "hill_modes": int(record["score"]["modes"]),
        "run_refusal": False,
    }
    result.update(judge(ln_kappa))
    return result


@contextmanager
def ipi_environment(ipi_root, work):
    keys = ("IPI", "IPI_WORK", "IPI_FORCE_COUNT")
    original = {key: os.environ.get(key) for key in keys}
    try:
        os.environ["IPI"] = str(ipi_root)
        os.environ["IPI_WORK"] = str(work)
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def once_ipi(ipi_root, scratch, run_id, core, max_factor=MAX_FACTOR):
    with ipi_environment(ipi_root, scratch / "ipi"):
        return ipi_ladder(scratch, run_id, core, max_factor)


def ipi_ladder(scratch, run_id, core, max_factor):
    sys.path.insert(0, str(SRC))
    import bench_presub11 as bp

    rows = []
    previous = None
    total_forces = 0
    factor = START_FACTOR
    stop_reason = None
    while factor <= max_factor and total_forces < MAX_FORCES:
        nbeads = max(2, int(round(factor * 300.0 / TEMPERATURE_VAL)))
        work = scratch / f"run-{run_id:03d}" / f"n{nbeads}"
        row, restart = run_rung(
            work, nbeads, previous, factor, run_id, core
        )
        rows.append(row)
        total_forces += row["forces"]
        if restart is not None:
            previous = restart
        quadratic, quartic, model, reached = bp.fit_status(rows)
        if model is not None:
            stop_reason = "own_bar"
            break
        if total_forces >= MAX_FORCES:
            stop_reason = "force_cap"
            break
        factor *= 2
    if stop_reason is None:
        stop_reason = "factor_cap"
    quadratic, quartic, model, reached = bp.fit_status(rows)
    if model == "p2":
        reported = quadratic
    elif model == "p4":
        reported = quartic
    else:
        reported = None
    refusals = sum(1 for r in rows if r.get("refusal"))
    result = {
        "converged_ln_kappa": reported,
        "optimization_converged": all(
            r["optimization_converged"] for r in rows
        ),
        "ladder_meets_own_bar": model is not None,
        "ladder_model": model,
        "ladder_reached_full_beads": reached,
        "ladder_stop_reason": stop_reason,
        "ladder_total_forces": total_forces,
        "quadratic_limit": quadratic,
        "quartic_limit": quartic,
        "rung_refusals": refusals,
        "run_refusal": refusals > 0 and reported is None,
        "ladder": rows,
    }
    result.update(judge(reported, ladder_converged=(model is not None)))
    return result


def run_once(args):
    pin(args.core)
    if args.once == "spectral":
        payload = once_spectral()
    else:
        payload = once_ipi(
            args.ipi_root,
            args.scratch,
            args.run_id,
            args.core,
        )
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


def config_hashes():
    hashes = {}
    for fn in ("initial.xml", "continuation.xml", "config.json"):
        data = (CONFIG_DIR / fn).read_bytes()
        hashes[fn] = hashlib.sha256(data).hexdigest()
    return hashes


def campaign_header(ipi_root, core, cycles):
    sys.path.insert(0, str(SRC))
    import bench_presub11 as bp
    import numpy
    import scipy

    model = bp.cpu_model()
    memory = bp.memory_kib()
    boot_path = Path("/proc/sys/kernel/random/boot_id")
    boot_id = boot_path.read_text(encoding="ascii").strip()
    identity = hashlib.sha256(
        f"{model}\0{memory}\0{boot_id}".encode("utf-8")
    ).hexdigest()
    compiler = {
        "python": f"Python {platform.python_version()}",
        "gfortran": subprocess.check_output(
            ["gfortran", "--version"], text=True
        ).splitlines()[0],
    }
    return {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-d-ipi-lean",
        "arm_label": "memory-lean i-PI config",
        "started_at": now(),
        "machine": {
            "identity_sha256": identity,
            "cpu_model": model,
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "physical_memory_kib": memory,
            "os": bp.os_name(),
            "kernel": platform.release(),
        },
        "vm_memory_note": read_vm_memory_note(),
        "compiler": compiler,
        "libraries": {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "ipi": {
            "version": bp.ipi_version(ipi_root),
            "commit": git_commit(ipi_root),
        },
        "config_sha256": config_hashes(),
        "spectral_instanton_sha": git_commit(REPO),
        "samples_per_arm": cycles,
        "ln_kappa_bar": LN_KAPPA_BAR,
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
    proc = subprocess.Popen(
        command,
        cwd=REPO,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    rss, hwm, samples = 0, 0, 0
    while proc.poll() is None:
        st = read_proc_status(proc.pid)
        if st:
            samples += 1
            rss = max(rss, st.get("RssAnon", 0))
            hwm = max(hwm, st.get("VmHWM", 0))
        time.sleep(0.1)
    stdout, stderr = proc.communicate()
    wall = time.perf_counter() - t0
    ended_at = now()
    if proc.returncode != 0:
        sys.stderr.write(stdout)
        sys.stderr.write(stderr)
        raise SystemExit(
            f"sample failed: {step['arm']} rc={proc.returncode}"
        )
    payload = json.loads(result.read_text(encoding="utf-8"))
    outer_proc = decode_exit(proc.returncode)
    outer_proc["peak_rss_anon_kib"] = rss
    outer_proc["peak_vmhwm_kib"] = hwm
    outer_proc["samples_taken"] = samples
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
        "outer_process": outer_proc,
        "thread_setting": {key: "1" for key in THREAD_KEYS},
        "affinity": [args.core],
    }
    for key, value in payload.items():
        if key not in record:
            record[key] = value
    return record


def run_preflight(args):
    pin(args.core)
    pf_dir = args.scratch / "preflight"
    pf_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    spec = once_spectral()
    spec_wall = time.perf_counter() - t0
    spec["wall_s"] = spec_wall

    with ipi_environment(args.ipi_root, pf_dir / "ipi"):
        row, _restart = run_rung(
            pf_dir / "n32", 32, None, START_FACTOR, 0, args.core
        )
    report = {
        "preflight": True,
        "vm_memory_note": read_vm_memory_note(),
        "spectral_150K": spec,
        "ipi_lean_150K_factor16_n32": row,
    }
    atomic_write_text(
        pf_dir / "preflight.json", json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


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
    import bench_presub11 as bp
    import analyze_presub11_lean as az

    if git_commit(args.ipi_root) != IPI_COMMIT:
        raise SystemExit(f"i-PI must be at {IPI_COMMIT}")
    if bp.ipi_version(args.ipi_root) != "3.3.1":
        raise SystemExit("i-PI must report version 3.3.1")
    if not (args.ipi_root / "drivers" / "f90" / "driver.x").is_file():
        raise SystemExit("the i-PI Fortran driver is not built")
    if args.preflight:
        run_preflight(args)
        return

    pin(args.core)
    args.scratch.mkdir(parents=True, exist_ok=True)
    header = campaign_header(args.ipi_root, args.core, args.cycles)
    records = [header]
    atomic_write_text(args.samples_output, json.dumps(header) + "\n")
    for index, step in enumerate(schedule(args.cycles), start=1):
        record = spawn(args, step, index)
        records.append(record)
        content = "\n".join(json.dumps(r) for r in records) + "\n"
        atomic_write_text(args.samples_output, content)
        print(
            f"{index:02d} c{step['cycle']} {step['arm']} "
            f"{record['wall_s']:.6f} s {record['bar_verdict']}",
            flush=True,
        )
    summary = az.build_summary(records)
    atomic_write_text(
        args.summary_output, json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
