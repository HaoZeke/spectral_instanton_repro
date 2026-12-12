"""Check the rate definition, grid diagnostics and sensitivity of the H + H2 fit."""
import csv
import json
from pathlib import Path
import numpy as np

from audit import close, check, read


def main():
    archive = read("records/benchmarks/qmc_h3_diagnostics.json")
    grid = read("records/inputs/hydrogen/h3_2d_grid_augccpvtz.json")
    active = [p for p in grid["checks"] if "converged" in p]
    check(len(active) == 54 and all(p["converged"] for p in active),
          "52 distinct collinear solves and two evaluations for bending")
    boundary = [p for p in grid["checks"] if "converged" not in p]
    check(len(boundary) == 3 and all(min(p["r1"],p["r2"]) > 4.2 for p in boundary),
          "far-corner boundary")
    for surface in ("E_pbe0","E_ccsdt"):
        z = np.asarray(grid[surface])
        check(z.shape == (10,10) and np.isfinite(z).all() and (z==z.T).all(), "exchange")
    fits = {prior:read(f"results/checks/h3-{prior}.json") for prior in ("recorded","empirical")}
    rows = []
    for prior, fit in fits.items():
        check(fit["prior"] == prior and fit["draws"] == 200 and fit["dmc_evals"] == 17,
              "fit design")
        for model in ("pbe0","ccsdt","dmc_gp"):
            for t, r in fit[model]["rates"].items():
                temp = int(float(t))
                k = r["k_total_cm3_s"]
                close(k, r["k_tst_cm3_s"]*r["kappa"], "thermal WKB rate")
                old = archive[model]["rates"][t]["k_total_cm3_s"]
                sp = r["spectral_2d"]
                check((sp is not None) == (temp < .92*fit[model]["Tc_K"]), "diagnostic range")
                if sp is not None:
                    check(sp["stationary_index_one"] and sp["n_neg"]==1, "stationary diagnostic")
                rows.append(dict(prior=prior,model=model,T=temp,rate=k,
                                 archived_rate=old,relative_change=k/old-1,
                                 wkb=r["kappa"],spectral=sp["kappa"] if sp else None,
                                 residual=sp["max_residual"] if sp else None))
    check(len(rows)==30, "five temperatures for each surface and prior")
    with Path("results/csv/h3-sensitivity.csv").open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    gap = max(abs(r["relative_change"]) for r in rows if r["prior"] == "recorded")
    shift = (fits["empirical"]["dmc_gp"]["rates"]["300.0"]["k_total_cm3_s"] /
             fits["recorded"]["dmc_gp"]["rates"]["300.0"]["k_total_cm3_s"] - 1)
    report = dict(max_grid_rate_change=gap,prior_change_300=shift,
                  scf_retries=sum(r["pbe0_retry"]+r["uhf_retry"] for r in active),
                  max_hf_spin2=max(r["hf_spin2"] for r in active),
                  fixed_boundary=len(boundary), fits=2)
    Path("results/checks/hydrogen.json").write_text(json.dumps(report,indent=2)+"\n")
    macros = {"gridPct":f"{100*gap:.5f}", "priorPct":f"{100*shift:+.2f}",
              "spin":f"{report['max_hf_spin2']:.3f}"}
    for t in (200,300):
        r = fits["recorded"]["dmc_gp"]["rates"][f"{t}.0"]
        macros[f"wkb{t}"] = f"{r['kappa']:.3f}"
        macros[f"spectral{t}"] = f"{r['spectral_2d']['kappa']:.3f}"
    Path("results/hydrogen.tex").write_text(
        "".join(r"\defV{hfit.%s}{%s}" % pair+"\n" for pair in macros.items()))
    print(report)


if __name__ == "__main__":
    main()
