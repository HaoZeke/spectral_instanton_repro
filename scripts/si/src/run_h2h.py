"""Bead ladder, bead Newton and Newton-Krylov on H + CH4, at 300 K and 150 K.

    H2H_ALGO=/path/to/instanton-algo python3 scripts/si/src/run_h2h.py

H2H_ALGO is the directory of the A-spectral, H-multilevel and I-scout
packages. Their src/bench_h2h.py times eleven runs of each ring-polymer
method on the analytic gradient, with the Hessian taken as the same
central difference the spectral driver uses. This script runs that driver
on the current thread and writes data/h2h-analytic.json from its output.
The host block is the one every record of this repository carries,
without a host name. Every timing gets the order statistics that bound
its median and their coverage, and the spectral block is rebuilt from
data/cbe-analytic.json, so that record must be written first.
"""
import json
import os
import runpy
import shutil
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hoststamp import begin, finish  # noqa: E402

# The I-scout package imports its own bead module by name.
sys.path.pop(0)

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "h2h-analytic.json"
SPECTRAL = REPO / "data" / "cbe-analytic.json"


def coverage(n, low, high):
    """P(x_(low) <= median <= x_(high)) for n samples of any continuous distribution."""
    below = sum(comb(n, k) for k in range(low))
    above = sum(comb(n, k) for k in range(high, n + 1))
    return Fraction(2 ** n - below - above, 2 ** n)


def order_statistics(block):
    """Ranks of the bootstrap interval ends among the sorted samples, and their coverage."""
    s = sorted(block["samples"])
    low = s.index(block["bootstrap_95_low"]) + 1
    high = s.index(block["bootstrap_95_high"]) + 1
    assert low + high == len(s) + 1, (low, high)
    return {"n": len(s), "median": block["median"], "low": s[low - 1], "high": s[high - 1],
            "order_statistic_low": low, "order_statistic_high": high,
            "coverage": float(coverage(len(s), low, high)), "samples_sorted": s}


def main():
    algo = Path(os.environ["H2H_ALGO"]).resolve()
    package = algo / "A-spectral"
    results = package / "results"
    results.mkdir(exist_ok=True)
    shutil.copyfile(SPECTRAL, results / "cbe-analytic.json")
    host = begin()
    runpy.run_path(str(package / "src" / "bench_h2h.py"), run_name="__main__")
    raw = json.loads((results / "h2h-analytic.json").read_text())
    spectral = json.loads(SPECTRAL.read_text())
    out = {"host": finish(host), "command": "python3 scripts/si/src/run_h2h.py",
           "driver": "A-spectral/src/bench_h2h.py"}
    out.update({k: v for k, v in raw.items() if k not in ("host", "command", "spectral")})
    for case in out["cases"].values():
        for method in case["methods"].values():
            method["wall_s"].update(order_statistics(method["wall_s"]))
    out["spectral"] = {}
    for T in ("150", "300"):
        block = spectral["t" + T]
        out["spectral"][T] = {"kappa": block["score"]["kappa"],
                              "relative_to_ladder_mid": block["relative_to_analytic_ladder"],
                              "wall_s": order_statistics(block["wall_time"]),
                              "calls": block["calls"]}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
