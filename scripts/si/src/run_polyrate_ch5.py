#!/usr/bin/env python3
"""Six serial runs of the documented Polyrate test ch5j1tr1.

POLYRATE_EXE is the CH5 serial executable.
POLYRATE_ROOT is the Polyrate tree that holds poten/potch5j1.dat and
testrun/ch5/ch5j1tr1.dat.
The test is CH3 + H2 on the J1 surface, test file ch5j1tr1.
The log stores the wall time, the summed function-call count, and the
printed rates. It does not store a path.
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runlog import close_log, open_log  # noqa: E402
from stats import type7_summary  # noqa: E402

N = 6
CORE = 7
COMMAND = "python3 scripts/si/src/run_polyrate_ch5.py"
# Reference line in testo/ch5j1tr1.fu15 at 300 K, three significant figures.
REF_FORWARD_TST_300 = 1.52e-20


def parse_fu6(text):
    calls = [int(v) for v in re.findall(r"number of function calls was\s+(\d+)", text)]
    if "Reverse rates" not in text:
        raise RuntimeError("reverse rate table is missing")
    reverse = text.split("Reverse rates", 1)[1]
    forward = text.split("Reverse rates", 1)[0]

    def pair(block):
        marker = "TST/SCT"
        pos = block.find(marker)
        if pos < 0:
            raise RuntimeError("SCT table is missing")
        for line in block[pos:].splitlines():
            parts = line.split()
            if parts and parts[0] == "300.00" and len(parts) >= 3:
                return float(parts[1]), float(parts[2])
        raise RuntimeError("300 K SCT row is missing")

    def tst(block):
        marker = "TST         TST/W"
        pos = block.find(marker)
        if pos < 0:
            raise RuntimeError("TST table is missing")
        for line in block[pos:].splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "300.00":
                return float(parts[1])
        raise RuntimeError("300 K TST row is missing")

    fwd_sct = pair(forward)
    rev_sct = pair(reverse)
    return {
        "function_calls": int(sum(calls)),
        "forward_tst_300": tst(forward),
        "forward_cvt_sct_300": fwd_sct[1],
        "reverse_tst_300": tst(reverse),
        "reverse_cvt_sct_300": rev_sct[1],
    }


def once(exe, root, work):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    shutil.copy(root / "poten" / "potch5j1.dat", work / "potch5.dat")
    shutil.copy(root / "testrun" / "ch5" / "ch5j1tr1.dat", work / "poly.fu5")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe)], cwd=work, env=env, text=True, capture_output=True)
    seconds = time.perf_counter() - t0
    fu6 = (work / "poly.fu6").read_text(errors="replace") if (work / "poly.fu6").exists() else ""
    parsed = parse_fu6(fu6) if proc.returncode == 0 and fu6 else None
    # testo/ch5j1tr1.fu15 prints 1.52E-20 at 300 K. Three figures must match.
    rounded = float(f"{parsed['forward_tst_300']:.2e}") if parsed else None
    ok = rounded == REF_FORWARD_TST_300
    return seconds, ok, parsed, proc.returncode


def main():
    exe = Path(os.environ["POLYRATE_EXE"])
    root = Path(os.environ["POLYRATE_ROOT"])
    os.chdir(REPO)
    os.environ["TMPDIR"] = "var/scratch"
    Path("var/scratch").mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, {CORE})
    log, _fields = open_log(Path("logs/polyrate-ch5.log"), COMMAND)
    code = 1
    try:
        rows = []
        raw = Path("logs/raw/polyrate.jsonl")
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("")
        for i in range(1, N + 1):
            seconds, ok, parsed, rc = once(exe, root, Path("var/polyrate"))
            row = {
                "cycle": i,
                "family": "polyrate",
                "key": "ch5j1tr1",
                "seconds": seconds,
                "success": ok,
                "converged": ok,
                "energy": None if parsed is None else parsed["function_calls"],
                "gradient": None,
                "hessian": None,
                "force_calls": None,
                "action": None,
                "kappa": None if parsed is None else parsed["reverse_cvt_sct_300"],
                "kappa_ref": None,
                "rel": None,
                "returncode": rc,
                "forward_tst_300": None if parsed is None else parsed["forward_tst_300"],
                "reverse_cvt_sct_300": None if parsed is None else parsed["reverse_cvt_sct_300"],
            }
            rows.append(row)
            with raw.open("a", encoding="utf-8") as handle:
                import json
                handle.write(json.dumps(row) + "\n")
            log.write(
                f"cycle {i} polyrate ch5j1tr1 {seconds:.6f} s success {int(ok)} "
                f"calls {row['energy']} reverse_cvt_sct_300 {row['reverse_cvt_sct_300']}\n"
            )
            log.flush()
        walls = type7_summary([r["seconds"] for r in rows])
        log.write(
            f"median {walls['median']:.6g} q1 {walls['q1_type7']:.6g} "
            f"q3 {walls['q3_type7']:.6g} success {sum(r['success'] for r in rows)}/{N}\n"
        )
        code = 0 if all(r["success"] for r in rows) else 1
    finally:
        close_log(log, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
