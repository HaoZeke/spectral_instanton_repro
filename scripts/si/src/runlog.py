"""Log header for a timed or counted run.

The header is the UTC date, the machine type, the processor count, the CPU
model, the clone URL, the commit, the short status, the working directory
relative to the repository, the temporary directory, and the command.
The log ends with the exit code. Nothing here is a host name.
"""
import datetime
import os
import subprocess
from pathlib import Path


CLONE_URL = "https://github.com/lode-org/spectral-instanton"
REPO = Path(__file__).resolve().parents[3]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cpu_model():
    with open("/proc/cpuinfo", encoding="ascii") as handle:
        for line in handle:
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("model name is missing from the processor table")


def _bare_env():
    pin = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    env = os.environ.copy()
    for name in pin:
        env.pop(name, None)
    return env


def repo_relative(path=None):
    raw = Path.cwd() if path is None else Path(path)
    try:
        rel = raw.resolve().relative_to(REPO)
    except ValueError:
        return "."
    text = str(rel)
    return "." if text == "" else text


def header_lines(command):
    machine = subprocess.check_output(["uname", "-m"], text=True).strip()
    nproc = subprocess.check_output(["nproc"], env=_bare_env(), text=True).strip()
    model = cpu_model()
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--short"], cwd=REPO, text=True
    ).rstrip("\n")
    tmp = os.environ.get("TMPDIR", ".")
    tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD^{tree}"], cwd=REPO, text=True
    ).strip()
    # The log opens with the output of git rev-parse HEAD and of the tree.
    lines = [
        sha,
        tree,
        f"date_u: {utc_now()}",
        f"uname_m: {machine}",
        f"nproc: {nproc}",
        f"cpu_model: {model}",
        f"clone_url: {CLONE_URL}",
        f"git_head: {sha}",
        f"git_tree: {tree}",
        "git_status_short: " + (status if status else "clean"),
        f"pwd: {repo_relative()}",
        f"tmpdir: {tmp}",
        f"command: {command}",
    ]
    return "\n".join(lines) + "\n", {
        "uname_m": machine,
        "nproc": int(nproc),
        "cpu_model": model,
        "git_head": sha,
        "git_tree": tree,
    }


def open_log(path, command):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8")
    text, fields = header_lines(command)
    handle.write(text)
    handle.flush()
    return handle, fields


def close_log(handle, code):
    handle.write(f"exit_code: {int(code)}\n")
    handle.flush()
    handle.close()
