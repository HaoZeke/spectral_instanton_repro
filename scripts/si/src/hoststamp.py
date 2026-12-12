"""Host fields written into a timing record while that run is in progress."""
import datetime
import os
import platform
import subprocess
from pathlib import Path

import numpy
import scipy


_PIN = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _lscpu():
    text = subprocess.check_output(["lscpu"], text=True)
    fields = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        fields[key.strip()] = val.strip()
    return text, fields


def _memtotal():
    with open("/proc/meminfo", encoding="ascii") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                parts = line.split()
                return int(parts[1]), line.rstrip("\n")
    raise RuntimeError("MemTotal is missing from /proc/meminfo")


def git_head(path):
    """Commit of the checkout that holds path, and whether its tracked files under path differ."""
    path = Path(path).resolve()
    try:
        sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no", "--", "."], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "modified": None}
    return {"commit": sha, "modified": bool(diff.strip())}


def _libraries():
    out = {"numpy": numpy.__version__, "scipy": scipy.__version__}
    try:
        import numba
    except ImportError:
        out["numba"] = None
    else:
        out["numba"] = numba.__version__
    return out


def begin():
    """Read the machine at the start of a timed block. Do not edit this later."""
    mem_kb, mem_line = _memtotal()
    lscpu_text, fields = _lscpu()
    compilers = {"python3": f"Python {platform.python_version()}"}
    try:
        compilers["gfortran"] = subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError):
        compilers["gfortran"] = None
    return {
        "code": git_head(Path(__file__).resolve().parents[1]),
        "libraries": _libraries(),
        "cpu_model": fields.get("Model name"),
        "cpu_family": fields.get("CPU family"),
        "cpu_model_number": fields.get("Model"),
        "stepping": fields.get("Stepping"),
        "cpu_mhz": fields.get("CPU MHz") or fields.get("CPU max MHz"),
        "cpus": int(fields["CPU(s)"]),
        "threads_per_core": fields.get("Thread(s) per core"),
        "cores_per_socket": fields.get("Core(s) per socket"),
        "sockets": fields.get("Socket(s)"),
        "memtotal_kB": mem_kb,
        "memtotal_proc": mem_line,
        "thread_pinning": {key: os.environ.get(key) for key in _PIN},
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "timestamp_start": _now(),
        "compilers": compilers,
        "lscpu": lscpu_text,
    }


def finish(record):
    record["timestamp_end"] = _now()
    return record
