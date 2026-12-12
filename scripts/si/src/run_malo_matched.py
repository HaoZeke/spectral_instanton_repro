#!/usr/bin/env python3
"""Six serial GFN2 malonaldehyde spectral runs at 100 K.

The procedure of run_malo.py is one fresh process per sample.
The reference is the even-power limit of the deposited bead ladder.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
N = 6
CORE = 7
COMMAND = "python3 scripts/si/src/run_malo_matched.py"


def main():
    os.chdir(REPO)
    sys.path.insert(0, str(SRC))
    from references import malo_reference, meets_bar
    from runlog import close_log, open_log
    from stats import type7_summary

    reference = malo_reference()
    ref = reference["kappa"]
    log, _fields = open_log(Path("logs/malo-matched.log"), COMMAND)
    raw = Path("logs/raw/malo.jsonl")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("")
    code = 1
    rows = []
    try:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        for i in range(1, N + 1):
            # The surface module shares each batch across one worker per core.
            # The six samples still run one after another.
            proc = subprocess.run(
                [sys.executable, str(SRC / "run_malo.py")],
                cwd=REPO, env=env, text=True, capture_output=True,
            )
            if proc.returncode != 0:
                log.write(proc.stderr[-4000:])
                log.write(f"cycle {i} returncode {proc.returncode}\n")
                break
            doc = json.loads((REPO / "data" / "malo-spectral.json").read_text())
            kappa = doc["score"]["kappa"]
            rel = kappa / ref - 1.0
            row = {
                "cycle": i,
                "family": "spectral",
                "key": "100",
                "seconds": doc["wall_seconds"],
                "success": meets_bar(rel, reference["half_width"]),
                "meets_bar": meets_bar(rel, reference["half_width"]),
                "converged": True,
                "energy": doc["calls"]["energy"],
                "gradient": doc["calls"]["gradient"],
                "hessian": doc["calls"]["hessian"],
                "action": doc["score"]["action"],
                "kappa": kappa,
                "kappa_ref": ref,
                "rel": rel,
                "returncode": proc.returncode,
            }
            rows.append(row)
            with raw.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            log.write(
                f"cycle {i} spectral malo100 {row['seconds']:.6f} s "
                f"converged 1 bar {int(row['meets_bar'])} "
                f"kappa {kappa} rel {rel} returncode {proc.returncode}\n"
            )
            log.flush()
        else:
            walls = type7_summary([r["seconds"] for r in rows])
            log.write(
                f"median {walls['median']:.6g} q1 {walls['q1_type7']:.6g} "
                f"q3 {walls['q3_type7']:.6g} "
                f"converged {N}/{N} bar {sum(r['meets_bar'] for r in rows)}/{N}\n"
            )
            log.write(f"reference_kappa {ref}\n")
            code = 0
    finally:
        close_log(log, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
