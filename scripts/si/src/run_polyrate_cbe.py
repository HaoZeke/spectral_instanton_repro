#!/usr/bin/env python3
"""Six serial Polyrate runs of H + CH4 on the CBE gradient.

POLYRATE_EXE is the executable linked to the CBE surface.
The geometry is data/polyrate-cbe-geom.json.
The log stores the wall time and the function-call lines from the output.
"""
import json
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
COMMAND = "python3 scripts/si/src/run_polyrate_cbe.py"


def geom_block(coords, atoms):
    lines = ["  GEOM"]
    for i in atoms:
        a, b, c = coords[i - 1]
        lines.append(f"   {i:d}  {a:16.8f} {b:16.8f} {c:16.8f}")
    lines.append("  END")
    return "\n".join(lines)


def input_text(doc):
    reactant = doc["reactant_bohr"]
    saddle = doc["saddle_bohr"]
    return f"""*General
  TITLE
 H + CH4 CBE
  END
  ATOMS
    1 H
    2 C
    3 H
    4 H
    5 H
    6 H
  END
  INPUNIT AU
  OUTUNIT AU
*SECOND
  FPRINT
*OPTIMIZATION
  DLX2 0.0001
  NITER 20
  PRINT
*REACT1
{geom_block(reactant, [1, 2, 3, 4, 5])}
  SPECIES NONLINRP
  NOPROJECT
  ELEC
    1 0.0
  END
*REACT2
  STATUS 2
{geom_block(reactant, [6])}
  SPECIES ATOMIC
  ELEC
    2 0.0
  END
*START
{geom_block(saddle, [1, 2, 3, 4, 5, 6])}
  SPECIES NONLINTS
  NOPROJECT
  ELEC
    2 0.0
  END
*PATH
  SCALEMASS 1.0
  SSTEP 0.01
  NSTEPS 200
  RPM ESD
  INH 5
  IDIRECT 1
  SRANGE
    slp 1.5
    slm -1.5
  END
*TUNNEL
  ZCT
  SCT
*RATE
  SIGMAF 4
  TST
  CVT
  TEMP
    300.
  END
"""


def parse_output(text):
    """Read the documented kappa block and the CVT/SCT rate line."""
    calls = [int(v) for v in re.findall(r"number of function calls was\s+(\d+)", text)]
    lines = text.splitlines()
    tst = None
    sct_kappa = None
    sct_rate = None

    def following(i):
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        return lines[j].split() if j < len(lines) else []

    for i, line in enumerate(lines):
        if tst is None and "TST/W" in line and "SCT" not in line and "Forward" not in line:
            nxt = following(i)
            if len(nxt) >= 5 and nxt[0].startswith("300"):
                tst = float(nxt[1])
        if "ZCT" in line and "SCT" in line and "notunn" not in line and "TST" not in line:
            nxt = following(i)
            if len(nxt) == 3 and nxt[0].startswith("300"):
                sct_kappa = float(nxt[2])
        if sct_rate is None and line.strip().endswith("CVT/SCT") and "nt" not in line:
            nxt = following(i)
            if len(nxt) >= 3 and nxt[0].startswith("300"):
                sct_rate = float(nxt[2])
    if not calls or tst is None or sct_kappa is None or sct_rate is None:
        raise RuntimeError("function calls, the TST rate, or the SCT factor are missing")
    return {
        "function_calls": int(sum(calls)),
        "tst_300": tst,
        "sct_300": sct_rate,
        "sct_kappa": sct_kappa,
        "kappa": sct_kappa,
        "call_lines": calls,
    }


def once(exe, work, fu5):
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "poly.fu5").write_text(fu5)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run([str(exe)], cwd=work, env=env, text=True, capture_output=True)
    seconds = time.perf_counter() - t0
    fu6 = (work / "poly.fu6").read_text(errors="replace") if (work / "poly.fu6").exists() else ""
    parsed = None
    if proc.returncode == 0 and fu6:
        parsed = parse_output(fu6)
        parsed["surf_calls"] = _count_file(work / "cbe_surf.count")
        parsed["hess_calls"] = _count_file(work / "cbe_hess.count")
    return seconds, parsed, proc.returncode


def _count_file(path):
    if not path.exists():
        return None
    return int(path.read_text().split()[0])


def main():
    exe = Path(os.environ["POLYRATE_EXE"])
    os.chdir(REPO)
    os.environ["TMPDIR"] = "var/scratch"
    Path("var/scratch").mkdir(parents=True, exist_ok=True)
    doc = json.loads((REPO / "data" / "polyrate-cbe-geom.json").read_text())
    fu5 = input_text(doc)
    # Read nproc before pinning, so the hardware line is the machine count.
    log, _fields = open_log(Path("logs/polyrate-cbe.log"), COMMAND)
    os.sched_setaffinity(0, {CORE})
    code = 1
    try:
        rows = []
        raw = Path("logs/raw/polyrate-cbe.jsonl")
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("")
        for i in range(1, N + 1):
            seconds, parsed, rc = once(exe, Path("var/polyrate-cbe"), fu5)
            from references import cbe_reference, meets_bar

            reference = cbe_reference()["300"]
            ref = reference["kappa"]
            kappa = None if parsed is None else parsed["kappa"]
            rel = None if kappa is None else kappa / ref - 1.0
            meets = meets_bar(rel, reference["half_width"])
            # A finite SCT rate means the tunnelling option finished.
            converged = parsed is not None
            row = {
                "cycle": i,
                "family": "polyrate",
                "key": "cbe300",
                "seconds": seconds,
                "success": meets,
                "meets_bar": meets,
                "converged": converged,
                "energy": None if parsed is None else parsed["surf_calls"],
                "gradient": None if parsed is None else parsed["surf_calls"],
                "hessian": None if parsed is None else parsed["hess_calls"],
                "force_calls": None if parsed is None else parsed["surf_calls"],
                "action": None,
                "kappa": kappa,
                "kappa_ref": ref,
                "rel": rel,
                "tst_300": None if parsed is None else parsed["tst_300"],
                "sct_300": None if parsed is None else parsed["sct_300"],
                "returncode": rc,
                "call_lines": None if parsed is None else parsed["call_lines"],
            }
            rows.append(row)
            with raw.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            log.write(
                f"cycle {i} polyrate cbe300 {seconds:.6f} s "
                f"converged {int(converged)} bar {int(meets)} "
                f"surf {row['energy']} hess {row['hessian']} "
                f"tst_300 {row['tst_300']} sct_300 {row['sct_300']} "
                f"kappa {kappa} rel {rel} returncode {rc}\n"
            )
            log.flush()
        walls = type7_summary([r["seconds"] for r in rows])
        log.write(
            f"median {walls['median']:.6g} q1 {walls['q1_type7']:.6g} "
            f"q3 {walls['q3_type7']:.6g} "
            f"converged {sum(r['converged'] for r in rows)}/{N} "
            f"bar {sum(r['meets_bar'] for r in rows)}/{N}\n"
        )
        log.write("surf_calls: each call returns the energy and the analytic gradient\n")
        log.write("hess_calls: one count per numerical Hessian entry in the potential hook\n")
        code = 0 if all(r["converged"] for r in rows) else 1
    finally:
        close_log(log, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
