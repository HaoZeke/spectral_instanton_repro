"""Vary both cutoffs on the analytic Eckart problem and retain signed errors."""
import csv
import json
from pathlib import Path
import sys

from audit import check, close, read

sys.path.insert(0, str(Path("scripts").resolve()))
import worked_eckart as wk


def sweep():
    data = read("results/checks/worked-eckart.json")
    reference = data["closed_form"]["log_kappa"]
    records = []
    c = wk.exact_coefficients(wk.K_EXACT)
    for k in (*wk.K_SCAN, wk.K_CONV):
        c, _ = wk.cosine_newton(k, 2 * k, c_start=c)
        for j in wk.HILL_SCAN:
            value, inertia = wk.log_kappa_cosine(c, M_hill=j, M_quad=2*k, tail="exact")
            err = value - reference
            records.append(dict(K=k, J=j, negative_modes=inertia, log_kappa=value,
                                signed_error=err, accepted=int(inertia == 1 and abs(err) < wk.TOL)))
    lookup = {(row["K"], row["J"]): row for row in records}
    for r in data["spectral_dealiased"]:
        close(lookup[r["K"], max(wk.HILL_SCAN)]["signed_error"], r["abs_error_log_kappa"],
              "orbit scan", atol=1e-13)
    for r in data["hill_cutoff"]:
        close(lookup[wk.K_CONV, r["M"]]["signed_error"], r["closure_exact_tail"],
              "Hill scan", atol=1e-13)
    check(lookup[20, 128]["accepted"] and lookup[33, 24]["accepted"], "single-axis limits")
    check(not lookup[20, 24]["accepted"], "joint error at separate thresholds")
    check(lookup[20, 32]["accepted"] and lookup[24, 24]["accepted"], "joint refinement")
    check(not lookup[33, 2]["accepted"], "wrong Morse index")
    return records, lookup


def main():
    records, lookup = sweep()
    with Path("results/csv/eckart-joint.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    selected = [(20,128), (33,24), (20,24), (20,32), (24,24), (24,32)]
    summary = {f"K{k}J{j}": lookup[k,j] for k,j in selected}
    lines = []
    for key, row in summary.items():
        mantissa, power = f"{abs(row['signed_error']):.3e}".split("e")
        lines.append(r"\defV{joint.%s}{%s\times 10^{%d}}" % (key, mantissa, int(power)))
    Path("results/joint.tex").write_text("\n".join(lines) + "\n")
    Path("results/checks/joint.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
