"""Check numerical identities independently of the plotting and table code."""
import hashlib
import json
import math
from pathlib import Path
import sys


def check(ok, label):
    if not ok:
        raise ValueError(label)


def close(x, y, label, *, atol=0.0, rtol=2e-13):
    check(math.isfinite(x) and math.isfinite(y)
          and math.isclose(x, y, rel_tol=rtol, abs_tol=atol), f"{label}: {x} != {y}")


def read(path):
    return json.loads(Path(path).read_text())


def eckart(data):
    p = data["parameters"]
    b = p["beta"] * p["omega_b"] / (2 * math.pi)
    alpha = 2 * math.pi * p["V0"] / p["omega_b"]
    close(b, 2, "reduced inverse temperature")
    close(alpha, 12, "barrier parameter")
    # Integrate the classical orbit at its turning energy E = V0 / b^2.
    energy = p["V0"] / b**2
    action = 2 * alpha * (1 - 1 / b) + p["beta"] * (energy - p["V0"])
    ref = math.log(2) + 0.5 * math.log(math.pi * alpha / b) - action
    close(action, data["closed_form"]["action_from_top"], "action relative to saddle")
    close(ref, data["closed_form"]["log_kappa"], "analytic log factor")
    tol = 1e-7
    close(tol, data["tolerance_log_kappa"], "target")
    for group in ("spectral_dealiased", "spectral_aliased", "beads", "beads_extrapolated"):
        for r in data[group]:
            # The historical field holds a signed difference in logs.
            close(r["log_kappa"] - ref, r["abs_error_log_kappa"], group, atol=1e-14)
    orbit = data["spectral_dealiased"]
    hill = data["hill_cutoff"]
    for row in orbit + data["beads"]:
        check(row["negative_modes"] == 1, "wrong orbit index")
    check(hill[0]["negative_modes"] == 0 and hill[0]["M"] == 2, "coarse-window control")
    check(all(r["negative_modes"] == 1 for r in hill[1:]), "wrong Hill index")
    check(abs(orbit[-1]["log_kappa"] - ref) < tol, "cosine solution misses target")
    check(abs(hill[-1]["closure_exact_tail"]) < tol, "Hill determinant misses target")
    check(abs(data["beads_extrapolated"][-1]["log_kappa"] - ref) < tol,
          "three-rung extrapolation misses target")
    first_k = next(r["K"] for r in orbit if abs(r["log_kappa"] - ref) < tol)
    first_j = next(r["M"] for r in hill if r["negative_modes"] == 1
                   and abs(r["closure_exact_tail"]) < tol)
    return dict(log_kappa=ref, kappa=math.exp(ref), action=action,
                first_sampled_K=first_k, first_sampled_J=first_j,
                finest_orbit_error=orbit[-1]["log_kappa"] - ref,
                finest_hill_error=hill[-1]["closure_exact_tail"])


def cbe(doc, temperatures=("150", "300")):
    output = {}
    for temp in temperatures:
        ladder = doc["record_beta"][temp]
        header, rungs = ladder["header"], ladder["rungs"]
        beta = header["beta"]
        close(beta, 1 / (3.1668152e-6 * int(temp)), "record temperature")
        check(rungs[-1]["N"] == 16384, "incomplete reference ladder")
        for i, row in enumerate(rungs):
            n = row["N"]
            check(not i or n == 2 * rungs[i - 1]["N"], "non-doubling ladder")
            check((row["negative_even"], row["negative_odd"]) == (1, 0), "wrong ring inertia")
            # Six rigid motions and one phase direction are absent from this product.
            norm = 7 * math.log(n) - (18 * n - 7) * math.log(beta / n)
            raw = norm - 0.5 * (row["log_det_even"] + row["log_det_odd"])
            # Cancellation between O(N log N) terms limits the precision of this check.
            close(raw, row["raw"], "bordered determinant", atol=8 * math.ulp(norm))
            logk = (row["raw"] + row["phase_log"] + row["log_rot"]
                    + header["saddle_log_2sinh"] - row["action"])
            close(logk, row["log_kappa"], "saddle normalization")
            close(math.exp(logk), row["kappa"], "ring factor")
        a, b, c = [row["log_kappa"] for row in rungs[-3:]]
        ratio = (c - b) / (b - a)
        check(0 < ratio < 1, "non-contracting ladder")
        # These endpoints assume subsequent step ratios stay in the indicated interval.
        ends = sorted(c + (c - b) * r / (1 - r) for r in (ratio, 0.25))
        close(ratio, ladder["bracket"]["last_ratio"], "observed ratio")
        lo, hi = map(math.exp, ends)
        ref = doc["reference"][temp]
        close(lo, ref["kappa_low"], "lower endpoint")
        close(hi, ref["kappa_high"], "upper endpoint")
        close((hi + lo) / 2, ref["kappa_mid"], "midpoint")
        close((hi - lo) / (hi + lo), ref["relative_half_width"], "relative width", atol=2e-15)
        output[temp] = dict(rungs=len(rungs), ratio=ratio, midpoint=ref["kappa_mid"],
                            relative_half_width=ref["relative_half_width"])
    return output


def switches(ref, source="records/benchmarks/elja/call_switches_profile.txt"):
    profile = Path(source).read_text().splitlines()
    driver = Path("scripts/si/call_switches/main.rs").read_bytes()
    check("driver_sha256=" + hashlib.sha256(driver).hexdigest() in profile, "driver mismatch")
    cases, repeats = {}, {}
    flags = ("false", "true")
    expected = {f"{t}/interp={i}/root={r}" for t in ref for i in flags for r in flags}
    for line in profile:
        if " CALL_SWITCHES " not in line:
            continue
        r = dict(item.split("=", 1) for item in line.split() if "=" in item)
        check("error" not in r and r["T"] in ref, "invalid switch trial")
        check(int(r["forces"]) > 0 and int(r["hvps"]) > 0, "missing force or product")
        check(math.isfinite(float(r["bar"])) and 0 < float(r["bar"]), "missing error estimate")
        check(math.isfinite(float(r["wall"])) and float(r["wall"]) > 0, "invalid timing")
        equiv = int(r["forces"]) + 2 * int(r["hvps"])
        check(equiv == int(r["equivalents"]), "gradient-equivalent count")
        t = r["T"]
        delta = float(r["ln_kappa"]) - math.log(ref[t]["midpoint"])
        if t in ("300", "150"):
            close(delta, float(r["gap"]), "printed switch difference", atol=5e-13, rtol=5e-4)
        else:
            # The frozen two-temperature driver has no independent reference at 100 K.
            check(t == "100" and math.isnan(float(r["gap"])), "unknown comparison")
        check(math.isfinite(delta), "invalid tunneling factor")
        rel = math.expm1(delta)
        key = f'{t}/interp={r["interp"]}/root={r["root"]}'
        trials = repeats.setdefault(key, set())
        check(r["rep"] in ("1", "2", "3") and r["rep"] not in trials, f"invalid repeat {key}")
        trials.add(r["rep"])
        row = dict(equivalents=equiv, forces=int(r["forces"]), hvps=int(r["hvps"]),
                   log_kappa=float(r["ln_kappa"]), estimate=float(r["bar"]), k=int(r["k"]),
                   relative_error=rel,
                   passes=abs(rel) + ref[t]["relative_half_width"] <= 1e-7)
        check(row == cases.setdefault(key, row), f"inconsistent repeats for {key}")
    check(cases.keys() == expected and all(len(rs) == 3 for rs in repeats.values()),
          "incomplete switch profile")
    return cases


def hydrogen(doc):
    points = doc["records"]
    check(len(points) == 17, "missing DMC geometry")
    sq = []
    for r in points:
        dy = r["e_dmc_ha"] - r["e_pbe0_ha"]
        close(dy, r["delta_dmc_pbe0_ha"], "energy correction", atol=2e-15)
        sq.append((dy - r["gp_loo_mean_ha"])**2)
    rmse = math.sqrt(math.fsum(sq) / len(points)) * 627.5094740631
    close(rmse, doc["gp_loo_rmse_kcal"], "conditional leave-one-out error")
    results = {}
    for surface in ("pbe0", "ccsdt", "dmc_gp"):
        for temperature, r in doc[surface]["rates"].items():
            close(r["kappa"], math.exp(r["ln_kappa"]), "WKB factor")
            rate = r["k_tst_cm3_s"] * r["kappa"]
            close(rate, r["k_total_cm3_s"], "WKB rate")
            if surface == "dmc_gp":
                t = str(int(float(temperature)))
                diag = r["spectral_2d"]
                results[t] = dict(wkb=r["kappa"], ratio=rate / doc["lit_exact_qd"][t],
                                  diagnostic=None if diag is None else diag["kappa"])
    check(set(results) == {"200", "250", "300", "350", "400"}, "temperature grid")
    return dict(fixed_fit_rmse_kcal=rmse, rates=results)


def malonaldehyde():
    """Compare the orbit searches separately from the reported rate calculation."""
    gp = read("records/data/gp-run7.json")
    production = read("records/data/malo-spectral.json")
    sc = production["score"]
    q = production["nq"]
    corrections = sc["log_rot"] + sc["log_2sinh"]
    close(sc["phase"], 0.5 * math.log(2 * math.pi * sc["b_int"]), "phase normalization")
    close(sc["log_kappa"], sc["raw"] - sc["action"] + sc["phase"] + corrections,
          "malonaldehyde log factor")
    close(sc["kappa"], math.exp(sc["log_kappa"]), "malonaldehyde factor")
    check(sc["cutoff_test_met"] and 4 * sc["modes"] < q, "malonaldehyde Hill cutoff")
    for step in sc["cutoff_tried"]:
        check(4 * step["modes"] < q, "aliased trial window")
    final = sc["cutoff_tried"][-1]
    check(final["test_met"] and final["modes"] == sc["modes"], "last accepted window")
    check(max(final["bound"], final["third_band"]) < sc["cutoff_tolerance"],
          "malonaldehyde estimated tails")

    direct, surrogate = gp["direct"], gp["gp"]
    comparison = surrogate["kappa"]
    last = direct["stages"][-1]
    other = surrogate["stages"][-1]
    check(last["nq"] == comparison["nq"], "different grids in direct and GP evaluations")
    check(direct["calls"] == last["calls"], "direct search ledger")
    check(last["K"] == other["K"] == gp["final_direct_K"], "different orbit sizes")
    close(last["kappa"], direct["kappas"][-1], "direct diagnostic")
    close(comparison["kappa"], math.exp(comparison["log_kappa"]), "GP diagnostic")
    for key in ("gradient", "hessian", "displaced_gradients", "gradient_evaluations"):
        check(other["calls"][key] + comparison["hill"][key] == surrogate["calls"][key],
              f"GP search plus final determinant: {key}")
    d_steps = []
    prev = 0
    for stage, trial in zip(direct["stages"], surrogate["stages"], strict=True):
        check(stage["K"] == trial["K"] and trial["converged"], "different orbit ladder")
        calls = stage["calls"]
        panels = 2 * stage["K"] + 1
        steps, extra = divmod(calls["hessian"] - prev, panels)
        check(steps > 0 and not extra, "inconsistent Jacobian sampling")
        prev = calls["hessian"]
        check(calls["gradient"] + calls["displaced_gradients"] == calls["gradient_evaluations"],
              "direct gradient count")
        d_steps.append(steps)
    total = direct["calls"]["gradient_evaluations"]
    used = other["calls"]["gradient_evaluations"]

    # Subtract the recorded terms without assuming that both calculations
    # use identical saddle or rotational normalizations.
    delta = comparison["log_kappa"] - sc["log_kappa"]
    phase = 0.5 * math.log(other["b_int"] / sc["b_int"])
    raw = comparison["raw"] - sc["raw"]
    action = comparison["action"] - sc["action"]
    return dict(search_gradient_ratio=total / used, direct_newton_steps=d_steps,
                grid=last["nq"], reported_grid=q, shared_grid_rel=comparison["kappa"]/last["kappa"]-1,
                search_to_reported_relative=math.expm1(delta), log_difference=delta,
                change_in_raw=raw, change_in_action=action, change_in_phase=phase,
                unassigned_log_difference=delta - (raw - action + phase))


def records():
    stored = eckart(read("records/data/worked-eckart.json"))
    computed = read("results/checks/eckart.json")
    for key in ("first_sampled_K", "first_sampled_J", "log_kappa"):
        close(stored[key], computed[key], key)
    ref = cbe(read("records/data/records/cbe-jet-ring.json"))
    return dict(eckart=stored, cbe=ref, switches=switches(ref), malonaldehyde=malonaldehyde(),
                hydrogen=hydrogen(read("records/benchmarks/qmc_h3_diagnostics.json")))


if __name__ == "__main__":
    mode, out = sys.argv[1:]
    if mode == "eckart":
        report = eckart(read("results/checks/worked-eckart.json"))
    elif mode == "records":
        report = records()
    else:
        raise ValueError(mode)
    Path(out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified {mode} -> {out}")
