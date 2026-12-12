"""Check methane work counts for the continuation and chord Hessian options."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from audit import check, close, read
from compiled import profile

TAG = "jcp-2026.3"
DRIVER = Path("scripts/si/call_carry/main.rs")
RECORD = Path("records/benchmarks/elja/call_carry_profile.txt")
TEMPERATURES = ("300", "200", "150", "100")
OPTIONS = ("t", "i", "r", "ir", "c", "ic", "rs", "irs", "rsc", "irsc")
FLAGS = ("interp", "root", "secant", "carry")


def configurations(path):
    lines = path.read_text().splitlines()
    digest = hashlib.sha256(DRIVER.read_bytes()).hexdigest()
    check("driver_sha256=" + digest in lines, "methane driver mismatch")
    ref = read("results/checks/records.json")["cbe"]
    groups = {}
    for line in lines:
        if " CALL_SWITCHES " not in line:
            continue
        row = dict(item.split("=", 1) for item in line.split() if "=" in item)
        check("error" not in row, line)
        check(all(row[k] in ("true", "false") for k in FLAGS), line)
        option = "".join(k[0] for k in FLAGS if row[k] == "true") or "t"
        t, rep = row["T"], int(row["rep"])
        check(t in TEMPERATURES and option in OPTIONS, line)
        key = f"{t}/{option}"
        trial = groups.setdefault(key, {})
        check(rep in (1, 2, 3) and rep not in trial, f"invalid repeat {key}")
        forces, hvps = int(row["forces"]), int(row["hvps"])
        calls = int(row["equivalents"])
        check(forces > 0 and hvps > 0 and calls == forces + 2 * hvps, line)
        wall, logk, bar = map(float, (row["wall"], row["ln_kappa"], row["bar"]))
        check(all(map(math.isfinite, (wall, logk, bar))) and min(wall, bar) > 0, line)
        result = dict(forces=forces, hvps=hvps, equivalents=calls, log_kappa=logk,
                      k=int(row["k"]), estimate=bar)
        if t in ("300", "150"):
            delta = logk - math.log(ref[t]["midpoint"])
            close(delta, float(row["gap"]), "printed log ratio", atol=5e-13, rtol=5e-4)
            result["relative_error"] = math.expm1(delta)
            if option == "irsc":
                check(abs(result["relative_error"]) + ref[t]["relative_half_width"] <= 1e-7,
                      f"reference interval outside the target at {t} K")
        else:
            check(math.isnan(float(row["gap"])), "unexpected reference temperature")
        trial[rep] = result, wall

    check(len(groups) == len(TEMPERATURES) * len(OPTIONS), "incomplete methane profile")
    summary = {}
    for key, trial in groups.items():
        check(set(trial) == {1, 2, 3}, f"missing repeats for {key}")
        first = trial[1][0]
        check(all(row == first for row, _ in trial.values()), f"inconsistent repeats for {key}")
        summary[key] = dict(first, median_seconds=statistics.median(w for _, w in trial.values()))
    return dict(solver_tag=TAG, driver_sha256=digest, cases=summary)


def main(action, output):
    if action == "record":
        path = RECORD
    elif action == "repeat":
        path = output.with_suffix(".txt")
        profile(TAG, TEMPERATURES, path, driver=DRIVER, options=OPTIONS)
        check(path.read_text().startswith("solver_tag=" + TAG + " "), "incorrect solver tag")
    else:
        raise ValueError(action)
    data = configurations(path)
    output.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(TAG, len(data["cases"]), "configurations with three repeats")
    print("150 K, all four options:", data["cases"]["150/irsc"])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
