"""Distinguish CBE's derivative convention from the derivative of its energy."""
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "si" / "src"))
import bench_cbe_fast as bench
import pes_cbe
from audit import check, close

# Factor from the conversions of distance, energy and gradient in ch52008.f.
SCALE = (0.52918 * 0.03812) / 0.0201723


def check_gradient():
    """Differentiate the energy in the gradient direction away from the saddle."""
    x = np.load(bench.SADDLE)["x"].reshape(1, -1).copy()
    x[0, 0] += 0.08
    grad = pes_cbe.gradients(x)
    direction = grad / np.linalg.norm(grad)
    h = 2e-4
    energies = pes_cbe.energies(x + np.array([-2, -1, 1, 2])[:, None] * h * direction)
    finite = float(energies @ np.array([1, -8, 8, -1])) / (12 * h)
    observed = finite / float(np.sum(grad * direction))
    close(observed, SCALE, "CBE directional derivative", rtol=2e-8)
    return observed


def main():
    report = dict(chain_rule_scale=SCALE, directional_scale=check_gradient(), temperatures={})
    ref = json.loads((ROOT / "records/data/records/cbe-jet-ring.json").read_text())["reference"]
    for temperature in (300, 150):
        t = str(temperature)
        runs = {}
        for label, scale in (("driver", 1.0), ("chain", SCALE)):
            _, _, record = bench.run(temperature, derivative_scale=scale)
            result = record["score"]
            check(result["cutoff_test_met"], f"Hill cutoff at {temperature} K")
            runs[label] = {k: result[k] for k in ("log_kappa", "kappa", "action", "phase", "modes")}
            runs[label]["K"] = record["cosine_modes"]
        gap = math.expm1(runs["driver"]["log_kappa"] - math.log(ref[t]["kappa_mid"]))
        check(abs(gap) + ref[t]["relative_half_width"] <= 1e-7, f"CBE reference at {t} K")
        runs["relative_to_ring"] = gap
        runs["log_change"] = runs["chain"]["log_kappa"] - runs["driver"]["log_kappa"]
        report["temperatures"][t] = runs
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
