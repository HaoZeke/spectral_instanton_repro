"""Six serial one-core timings of the Stark–Werner rate at 70 K.

The median is the mean of the third and fourth sorted samples. The output
path is the first argument. Nothing here is a published rate.
"""
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from generic_instanton import rate
from pes_sw import stark_werner_fh2


def main(path):
    problem = stark_werner_fh2()
    samples = []
    gradients = []
    value = None
    for _ in range(6):
        started = time.perf_counter()
        out = rate(problem["pes"], problem["saddle"], problem["minima"], [70.0])
        samples.append(time.perf_counter() - started)
        row = out["points"][0]
        value = row["log_kappa"]
        gradients.append(int(row["calls"]["gradient"]))
    ordered = sorted(samples)
    median = 0.5 * (ordered[2] + ordered[3])
    payload = {
        "temperature_K": 70.0,
        "samples_s": samples,
        "median_s": median,
        "log_kappa": value,
        "gradients": gradients,
        "n": 6,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
