"""Stark–Werner rate at 5 K, continued from the converged 8 K orbit.

The output path is the first argument. The value is whatever the solver
emits. Nothing here is a published rate.
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from generic_instanton import rate
from pes_sw import stark_werner_fh2


def main(path):
    problem = stark_werner_fh2()
    out = rate(problem["pes"], problem["saddle"], problem["minima"], [5.0])
    row = out["points"][0]
    payload = {
        "temperature_K": 5.0,
        "log_kappa": row["log_kappa"],
        "error": row["error"],
        "calls": row["calls"],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
