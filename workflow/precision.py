"""Separate changes in the solver from sensitivity of the bead reference."""
import csv
import json
import math
from pathlib import Path

from audit import cbe, check, close, read, switches
from compiled import PROFILE_TAG
from refined import TAG, TEMPERATURES, check_profile, comparisons
from rings import START, TRIALS

FROZEN = "records/data/records/cbe-jet-ring.json"
PROFILE = Path("measurements/refined-profile.txt")
TARGET = 1e-7


def ladder_comparisons():
    frozen = read(FROZEN)
    data = {"archive": frozen}
    summaries = {"archive": cbe(frozen)}
    for trial, (ratio, goal) in TRIALS.items():
        doc = read(f"measurements/jet-rings-{trial}.json")
        data[trial] = doc
        summaries[trial] = comparisons(trial)
        check(doc["target"] == goal, f"wrong stopping request for {trial}")
        for t in TEMPERATURES:
            record = doc["record_beta"][t]
            close(record["header"]["temperature_K"], int(t) * ratio, "seed temperature")
            check(record["rungs"][0]["N"] == START[int(t)], "initial bead count")
            check(all(0 <= rung["gradient"] <= 1e-10 for rung in record["rungs"]),
                  "ring stopped above the comparison threshold")
    rows = []
    for t in TEMPERATURES:
        ref = summaries["archive" if t != "100" else "matched"][t]["midpoint"]
        for trial, doc in data.items():
            if t not in summaries[trial]:
                continue
            ladder = doc["record_beta"][t]
            summary = summaries[trial][t]
            bracket = ladder["bracket"]
            steps = ladder["rungs"]
            row = dict(T=int(t), trial=trial, beta=ladder["header"]["beta"],
                       seed_K=ladder["header"]["temperature_K"],
                       requested_gradient=doc.get("target"), rungs=len(steps),
                       largest_gradient=max(r["gradient"] for r in steps),
                       steps_8192=steps[-2]["newton_steps"], gradient_8192=steps[-2]["gradient"],
                       low=bracket["kappa_low"], high=bracket["kappa_high"],
                       midpoint=summary["midpoint"], half_width=summary["relative_half_width"],
                       relative_shift=summary["midpoint"] / ref - 1)
            close(row["midpoint"], ref, "reference sensitivity", rtol=TARGET)
            rows.append(row)
    return rows


def compare(rows):
    archived = switches(cbe(read(FROZEN)))
    corrected = check_profile(PROFILE)
    results = []
    for tag, cases in ((PROFILE_TAG, archived), (TAG, corrected)):
        for t in TEMPERATURES:
            if t == "100" and tag == PROFILE_TAG:
                continue
            trials = [r for r in rows if r["T"] == int(t)]
            check(len(trials) == (3 if t == "100" else 4), "incomplete reference trials")
            for interpolation in (False, True):
                for root in (False, True):
                    key = f"{t}/interp={str(interpolation).lower()}/root={str(root).lower()}"
                    case = cases[key]
                    kappa = math.exp(case["log_kappa"])
                    errors = {r["trial"] + "_" + side: kappa / r[side] - 1
                              for r in trials for side in ("low", "midpoint", "high")}
                    worst = max(errors, key=lambda e: abs(errors[e]))
                    max_error = abs(errors[worst])
                    reference = "matched" if t == "100" else "archive"
                    close(case["relative_error"], errors[reference + "_midpoint"],
                          "nominal signed difference", atol=5e-15)
                    if tag == TAG and not (root or interpolation):
                        check(max_error <= TARGET, "default solver fails the endpoint comparison")
                    results.append(dict(tag=tag, T=int(t), interpolation=interpolation,
                                        root=root, reference=reference, **case,
                                        max_error=max_error, worst=worst,
                                        meets_all=max_error <= TARGET))
    return results


def write_csv(name, rows):
    with Path(f"results/csv/cbe-{name}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report():
    trials = ladder_comparisons()
    results = compare(trials)
    write_csv("ring-sensitivity", trials)
    write_csv("checked-switches", results)
    Path("results/checks/precision.json").write_text(json.dumps(
        dict(target=TARGET, ladders=trials, solvers=results), allow_nan=False, indent=2) + "\n")
    lines, table = [], []

    def macro(key, value):
        lines.append(rf"\defV{{precision.{key}}}{{\num{{{value}}}}}")

    for row in trials:
        key = f'{row["trial"]}{row["T"]}'
        macro(key + ".shift", f'{row["relative_shift"]:+.3e}')
        macro(key + ".width", f'{row["half_width"]:.3e}')
        macro(key + ".mid", f'{row["midpoint"]:.10e}')
        macro(key + ".steps", row["steps_8192"])
    for row in results:
        if row["interpolation"]:
            continue
        version = row["tag"].split(".")[-1]
        predictor = "root" if row["root"] else "linear"
        values = [version, str(row["T"]), predictor]
        for field in ("forces", "hvps", "equivalents", "relative_error", "max_error", "estimate"):
            raw = row[field]
            value = raw if isinstance(raw, int) else format(
                raw, "+.2e" if field == "relative_error" else ".2e")
            values.append(rf"\num{{{value}}}")
            if row["tag"] == TAG:
                key = field.replace("_", "")
                macro(f'{predictor}{row["T"]}.{key}', value)
        table.append(" & ".join(values) + r" \\")
    macro("worst", format(max(r["max_error"] for r in results
                               if r["tag"] == TAG and not (r["root"] or r["interpolation"])), ".3e"))
    Path("results/precision.tex").write_text("\n".join(lines) + "\n")
    Path("results/tables/si-solver.tex").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    report()
