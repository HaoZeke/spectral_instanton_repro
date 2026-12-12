"""Stored malonaldehyde Hessians against analytic Hessians rebuilt on the ladder's surface.

scripts/si/data/malo_saddle.npz holds the minimum and the saddle of
data/records/stationary.json with a Hessian each. Every ring of the bead
ladder and the spectral run take the saddle Hessian from that file. This
script rebuilds both Hessians at the stored geometries with the settings of
pes_gfn2.py, reports the largest element difference of each, and the sinh
sum of the saddle at 100 K from the stored and from the rebuilt Hessian.
The minimum is the control: a stored Hessian that is the analytic Hessian
of its geometry is reproduced to the rounding of the SCF.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hoststamp import begin, finish  # noqa: E402
from pes_gfn2 import MASSES, SADDLE, evaluate, versions  # noqa: E402
from run_malo import TEMPERATURE  # noqa: E402
from spectral import KB_DEFAULT, ts_terms  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "records" / "malo-saddle-hessian.json"


def main():
    host = begin()
    z = np.load(SADDLE)
    xs = np.stack([z["minimum_x"], z["saddle_x"]]).astype(np.float64)
    e, g, h = evaluate(xs, 2)
    beta = 1.0 / (KB_DEFAULT * TEMPERATURE)
    rows = {}
    for i, name in enumerate(("minimum", "saddle")):
        stored = z[f"{name}_h"]
        rows[name] = {
            "energy_stored": float(z[f"{name}_e"]),
            "energy_rebuilt_minus_stored": float(e[i]) - float(z[f"{name}_e"]),
            "max_gradient": float(np.max(np.abs(g[i]))),
            "max_abs_hessian": float(np.max(np.abs(stored))),
            "max_abs_rebuilt_minus_stored": float(np.max(np.abs(h[i] - stored))),
        }
    stored_sum = ts_terms(xs[1], z["saddle_h"], MASSES, beta)["log_2sinh"]
    rebuilt_sum = ts_terms(xs[1], h[1], MASSES, beta)["log_2sinh"]
    rows["saddle"].update(temperature_K=TEMPERATURE, log_2sinh_stored=stored_sum,
                          log_2sinh_rebuilt=rebuilt_sum,
                          log_2sinh_rebuilt_minus_stored=rebuilt_sum - stored_sum)
    out = {"host": host, "command": "python3 scripts/si/src/check_malo_saddle.py",
           "engines": versions(), **rows}
    finish(out["host"])
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
