"""Eleven fresh i-PI climbs from the saddle. One temperature per process."""
import json
import os
import shutil
import sys
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import run_ipi_cbe as r
from hoststamp import begin, finish, git_head

def climb(temperature, run_id):
    z = np.load(r.SADDLE)
    base = r.WORK / "ipi-eleven" / f"t{int(temperature)}" / f"run{run_id:02d}"
    base.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ladder = []
    for n_half in (32, 64, 128):
        work = base / f"n{n_half}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        r.write_ts(work, z["x"], z["h"])
        tag = f"e{int(temperature)}r{run_id}n{n_half}"
        (work / "input.xml").write_text(r.input_xml(temperature, n_half, 100, tag))
        info = r.run_one(work, temperature, n_half, 100, tag)
        if not info["converged_marker"]:
            return {"failed": True, "half": n_half, "tail": info["tail"][-500:], "seconds": info["seconds"]}
        kap = r.score(work, temperature)
        kap["opt_seconds"] = info["seconds"]
        ladder.append(kap)
        print(f"T {temperature} run {run_id} full {kap['full_beads']} kappa {kap['kappa']:.8g} {info['seconds']:.2f}s", flush=True)
    ext = r.extrapolate(ladder)
    return {
        "ladder": [{k: row[k] for k in ("full_beads", "kappa", "log_kappa", "opt_seconds", "n_negative")} for row in ladder],
        "extrapolation": ext,
        "seconds": time.perf_counter() - t0,
    }

def main():
    temperature = float(sys.argv[1])
    out = r.REPO / "data" / f"ipi_eleven_{int(temperature)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    host = begin()
    runs = []
    for i in range(11):
        rec = climb(temperature, i)
        runs.append(rec)
        payload = {
            "temperature": temperature,
            "runs": runs,
            "command": "python3 scripts/si/src/run_ipi_eleven.py " + str(int(temperature)),
            "host": host,
            "ipi": git_head(r.IPI_ROOT),
        }
        if all("seconds" in rec and "extrapolation" in rec for rec in runs) and len(runs) >= 1:
            from stats import bootstrap_median
            payload["time"] = bootstrap_median([rec["seconds"] for rec in runs if "extrapolation" in rec])
            payload["kappa_inf_samples"] = [rec["extrapolation"]["kappa_inf"] for rec in runs if "extrapolation" in rec]
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"saved {len(runs)} / 11", flush=True)
    payload = json.loads(out.read_text())
    finish(payload["host"])
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("done", temperature)

if __name__ == "__main__":
    main()
