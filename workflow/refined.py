"""Evaluate the refined spectral solver beside independent bead estimates."""
from pathlib import Path
import sys

from audit import cbe, check, read, switches
from compiled import profile


TAG = "jcp-2026.2"
TEMPERATURES = ["300", "150", "100"]


def comparisons(trial):
    data = read(f"measurements/jet-rings-{trial}.json")
    check(data["tag"] == "v0.7.0" and data["trial"] == trial, "wrong ring trial")
    ladders = data["record_beta"]
    summary = {t: ladders[t]["bracket"] for t in TEMPERATURES}
    return cbe(dict(record_beta=ladders, reference=summary), TEMPERATURES)


def references():
    # Report the two frozen reference comparisons, augmented by the independent
    # matched-seed ladder at 100 K. All trials use the i-PI inverse temperature.
    frozen = cbe(read("records/data/records/cbe-jet-ring.json"))
    frozen["100"] = comparisons("matched")["100"]
    return frozen


def check_profile(path):
    check(path.read_text().startswith("solver_tag=" + TAG + " "), "profile provenance")
    rows = switches(references(), path)
    for name, row in rows.items():
        if "interp=false/root=false" in name:
            check(row["passes"], f"default solver fails at {name}")
        print(name, row)
    return rows


if __name__ == "__main__":
    target = Path(sys.argv[1])
    profile(TAG, TEMPERATURES, target)
    check_profile(target)
