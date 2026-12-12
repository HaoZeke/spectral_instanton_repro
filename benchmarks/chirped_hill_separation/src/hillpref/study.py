"""Run the synthetic Hill-prefactor study and write measurements."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from hillpref.counts import Counter
from hillpref.forman import monodromy_derivative, shoot_ratio, transfer_ratio
from hillpref.galerkin import sector_matrices
from hillpref.kink import convergence as kink_convergence
from hillpref.naive import drop_smallest_ratio
from hillpref.orbits import DoubleWell, Eckart, lame_eigenvalues, m_of_beta, separation_asymptotic


def _wrap(model, counter):
    def curvature(tau):
        arr = np.asarray(tau, dtype=float)
        counter.mark_geometry(int(arr.size))
        counter.mark_hvp(int(arr.size))
        return model.curvature(arr)

    def velocity(tau):
        arr = np.asarray(tau, dtype=float)
        counter.mark_geometry(int(arr.size))
        return model.velocity(arr)

    return curvature, velocity


def _hard_negative_count(galerkin):
    """Count eigenvalues below -1e-3, excluding a tiny ND translation Schur slot."""
    total = 0
    for name, sector in galerkin["sectors"].items():
        count = int(sector["n_below_1e-3"])
        schur = sector["schur"]
        if (
            name == "ND"
            and schur is not None
            and abs(schur) < 1e-3
            and sector["smallest"] < -1e-3
            and abs(sector["smallest"] - schur) < 1e-4
        ):
            count = max(0, count - 1)
        total += count
    return total


def _index(galerkin, nn_root):
    """Hard Galerkin negatives plus a soft NN root the -1e-3 cut would miss."""
    hard = _hard_negative_count(galerkin)
    nn_small = galerkin["sectors"]["NN"]["smallest"]
    soft = 0
    if np.isfinite(nn_root) and nn_root < 0.0:
        if nn_root > -1e-3:
            soft = 1
        elif not (nn_small < -1e-3):
            soft = 1
    return hard + soft, hard


def _double_well_case(beta_request, k_counts=(24, 32, 48, 64)):
    model = DoubleWell(beta_request)
    beta = model.beta
    row = {
        "system": "double_well",
        "beta_request": float(beta_request),
        "beta": beta,
        "modulus": model.m,
        "energy_residual": model.energy_residual(),
        "lame": model.lame(),
        "separation_asymptotic": separation_asymptotic(beta),
        "omega_ref": model.omega_ref,
    }
    methods = {}

    counter = Counter()
    curv, _vel = _wrap(model, counter)
    counter.mark_geometry(1)
    counter.mark_hvp(1)
    omega = np.sqrt(model.well_curvature())
    t0 = time.perf_counter()
    fine = shoot_ratio(curv, beta, omega, rtol=1e-10, atol=1e-12)
    coarse = shoot_ratio(curv, beta, omega, rtol=1e-8, atol=1e-10)
    methods["dop853_sectors"] = {
        **{k: fine[k] for k in fine if k != "sector_numerators"},
        "sector_numerators": fine["sector_numerators"],
        "log_abs_ratio_coarse": coarse["log_abs_ratio"],
        "stopping_bar": abs(fine["log_abs_ratio"] - coarse["log_abs_ratio"]),
        "seconds": time.perf_counter() - t0,
        **counter.as_dict(),
    }

    counter = Counter()
    curv, _vel = _wrap(model, counter)
    counter.mark_geometry(1)
    counter.mark_hvp(1)
    t0 = time.perf_counter()
    fine_t = transfer_ratio(curv, beta, omega, step=0.002)
    coarse_t = transfer_ratio(curv, beta, omega, step=0.004)
    methods["scaled_piecewise_transfer"] = {
        **{k: fine_t[k] for k in fine_t if k != "sector_numerators"},
        "log_abs_ratio_coarse": coarse_t["log_abs_ratio"],
        "stopping_bar": abs(fine_t["log_abs_ratio"] - coarse_t["log_abs_ratio"]),
        "seconds": time.perf_counter() - t0,
        **counter.as_dict(),
    }

    gal_rows = []
    counter = Counter()
    curv, vel = _wrap(model, counter)
    counter.mark_geometry(1)
    counter.mark_hvp(1)
    _ = model.well_curvature()
    t0 = time.perf_counter()
    by_k = {}
    for k in k_counts:
        gal = sector_matrices(curv, vel, beta / 4.0, omega, k)
        by_k[k] = gal
        gal_rows.append(gal)
    elapsed = time.perf_counter() - t0
    ext_coarse = 2.0 * by_k[48]["log_abs_ratio"] - by_k[24]["log_abs_ratio"]
    ext_fine = 2.0 * by_k[64]["log_abs_ratio"] - by_k[32]["log_abs_ratio"]
    for gal in gal_rows:
        gal.update(counter.as_dict())
        gal["seconds"] = elapsed
    methods["chirped_galerkin_schur"] = {
        "levels": gal_rows,
        "extrapolated_log_abs_ratio": float(ext_fine),
        "extrapolated_log_abs_ratio_coarse": float(ext_coarse),
        "stopping_bar": abs(ext_fine - ext_coarse),
        "euclidean_over_schur": float(
            by_k[64]["nd_euclidean_drop"] / by_k[64]["nd_metric_schur"]
        )
        if by_k[64]["nd_metric_schur"] not in (0.0, None)
        else None,
    }

    counter = Counter()
    curv, _vel = _wrap(model, counter)
    n = int(min(900, max(400, round(beta / 0.05))))
    t0 = time.perf_counter()
    naive = drop_smallest_ratio(curv, beta, omega, n)
    naive["seconds"] = time.perf_counter() - t0
    naive.update(counter.as_dict())
    methods["finite_difference_drop_smallest"] = naive

    shoot = methods["dop853_sectors"]
    gal_pack = methods["chirped_galerkin_schur"]
    lam_exact = row["lame"]["negative"]
    lam_num = shoot["nn_root"]
    lam_gal = gal_rows[-1]["sectors"]["NN"]["smallest"]
    rel = (lam_num - lam_exact) / lam_exact if lam_exact != 0 else np.nan
    rel_gal = (lam_gal - lam_exact) / lam_exact if lam_exact != 0 else np.nan
    index, hard = _index(gal_rows[-1], lam_gal)
    shoot_root_ok = bool(np.isfinite(rel) and abs(rel) < 1e-2 and abs(shoot["translation_endpoint"]) < 1e-7)
    gal_root_ok = bool(np.isfinite(rel_gal) and abs(rel_gal) < 1e-3)
    ratio_bar = gal_pack["stopping_bar"]
    ratio_ok = ratio_bar < 2e-3
    if shoot_root_ok:
        ratio_ok = ratio_ok and abs(shoot["log_abs_ratio"] - gal_pack["extrapolated_log_abs_ratio"]) < 5e-3
    if index != model.expected_negative:
        accepted = False
        refusal = "negative_mode_count"
    elif not (gal_root_ok and ratio_ok):
        accepted = False
        refusal = "not_converged_or_root_untrusted"
    else:
        accepted = True
        refusal = None
    row.update(
        {
            "methods": methods,
            "nn_root_relative_error": float(rel),
            "galerkin_root_relative_error": float(rel_gal),
            "root_trusted": bool(gal_root_ok),
            "shoot_root_trusted": bool(shoot_root_ok),
            "morse_index": int(index),
            "morse_hard_count": int(hard),
            "accepted": accepted,
            "refusal": refusal,
        }
    )
    return row


def _eckart_case(beta, k_counts=(24, 32, 48, 64)):
    model = Eckart(beta)
    counter = Counter()
    curv, vel = _wrap(model, counter)
    omega = model.omega_ref
    shoot = shoot_ratio(curv, model.beta, omega, rtol=1e-10, atol=1e-12)
    shoot_c = shoot_ratio(curv, model.beta, omega, rtol=1e-8, atol=1e-10)
    transfer = transfer_ratio(curv, model.beta, omega, step=0.002)
    by_k = {k: sector_matrices(curv, vel, model.beta / 4.0, omega, k) for k in k_counts}
    ext_coarse = 2.0 * by_k[48]["log_abs_ratio"] - by_k[24]["log_abs_ratio"]
    ext_fine = 2.0 * by_k[64]["log_abs_ratio"] - by_k[32]["log_abs_ratio"]
    gal = by_k[64]
    n = int(min(900, max(400, round(beta / 0.05))))
    naive = drop_smallest_ratio(curv, model.beta, omega, n)
    index, _hard = _index(gal, gal["sectors"]["NN"]["smallest"])
    bars = [
        abs(shoot["log_abs_ratio"] - shoot_c["log_abs_ratio"]),
        abs(ext_fine - ext_coarse),
        abs(ext_fine - shoot["log_abs_ratio"]),
    ]
    accepted = index == model.expected_negative and max(bars) < 5e-3
    return {
        "system": "eckart",
        "beta": model.beta,
        "crossover_beta": model.beta_crossover,
        "energy": model.E,
        "amplitude": model.A,
        "eom_residual": model.eom_residual(),
        "omega_ref": omega,
        "reference_note": "ω_ref = 1 lifts the free zero mode; Eckart tails are not a harmonic well",
        "dop853_log_abs_ratio": shoot["log_abs_ratio"],
        "dop853_sign": shoot["sign"],
        "dop853_nn_root": shoot["nn_root"],
        "dop853_translation_endpoint": shoot["translation_endpoint"],
        "dop853_stopping_bar": bars[0],
        "transfer_log_abs_ratio": transfer["log_abs_ratio"],
        "transfer_nn_root": transfer["nn_root"],
        "transfer_stopping_against_dop853": abs(transfer["log_abs_ratio"] - shoot["log_abs_ratio"]),
        "galerkin_log_abs_ratio": float(ext_fine),
        "galerkin_log_abs_ratio_raw": gal["log_abs_ratio"],
        "galerkin_sign": gal["sign"],
        "galerkin_k": gal["k_count"],
        "galerkin_alpha": gal["alpha"],
        "galerkin_nd_schur": gal["nd_metric_schur"],
        "galerkin_nd_euclidean_drop": gal["nd_euclidean_drop"],
        "galerkin_nd_euclidean_log_abs_ratio": gal["nd_euclidean_log_abs_ratio"],
        "galerkin_stopping_bar": bars[1],
        "galerkin_versus_dop853": bars[2],
        "euclidean_over_schur": float(gal["nd_euclidean_drop"] / gal["nd_metric_schur"])
        if gal["nd_metric_schur"] not in (0.0, None)
        else None,
        "naive_dropped": naive["dropped_eigenvalue"],
        "naive_smallest_two": naive["smallest_two"],
        "naive_log_abs_ratio_matched_count": naive["log_abs_ratio_matched_count"],
        "morse_index": int(index),
        "accepted": bool(accepted),
        "refusal": None if accepted else "negative_mode_count_or_unconverged",
        **counter.as_dict(),
    }


def _bump_case(beta=None):
    """Symmetry-preserving negative bump. The index must rise and be refused."""
    base = DoubleWell(14.0 if beta is None else beta)
    depth = 4.0
    width = 0.35

    def curvature(tau):
        arr = np.asarray(tau, dtype=float)
        w = np.asarray(base.curvature(arr), dtype=float)
        period = base.beta
        bump = np.exp(-(arr / width) ** 2)
        bump = bump + np.exp(-((arr - 0.5 * period) / width) ** 2)
        bump = bump + np.exp(-((arr - period) / width) ** 2)
        return w - depth * bump

    def velocity(tau):
        return base.velocity(tau)

    class Bumped:
        beta = base.beta
        expected_negative = 1  # the unperturbed expectation; the bump must break it

    omega = np.sqrt(base.well_curvature())
    counter = Counter()

    def counted_c(tau):
        arr = np.asarray(tau, dtype=float)
        counter.mark_geometry(int(arr.size))
        counter.mark_hvp(int(arr.size))
        return curvature(arr)

    def counted_v(tau):
        arr = np.asarray(tau, dtype=float)
        counter.mark_geometry(int(arr.size))
        return velocity(arr)

    shoot = shoot_ratio(counted_c, base.beta, omega, rtol=1e-9, atol=1e-11)
    gal = sector_matrices(counted_c, counted_v, base.beta / 4.0, omega, 32)
    f0 = shoot["sector_numerators"]["NN"]
    index, _hard = _index(gal, shoot["nn_root"])
    accepted = index == 1
    return {
        "system": "double_well_negative_bump",
        "beta": base.beta,
        "depth": depth,
        "width": width,
        "morse_index": int(index),
        "nn_root": shoot["nn_root"],
        "hard_negative_count": int(_hard),
        "galerkin_sectors_smallest": {
            name: gal["sectors"][name]["smallest"] for name in gal["sectors"]
        },
        "accepted": bool(accepted),
        "refusal": None if accepted else "extra_negative_mode",
        **counter.as_dict(),
    }


def _monodromy_check():
    model = DoubleWell(9.0)  # locks to the m≈0.5 period, request is only a start
    # Force the exactly tabulated modulus 1/2 by rebuilding from its period.
    from hillpref.orbits import beta_of_m

    model = DoubleWell(beta_of_m(0.5))
    counter = Counter()
    curv, _ = _wrap(model, counter)
    omega = np.sqrt(model.well_curvature())
    shoot = shoot_ratio(curv, model.beta, omega, rtol=1e-11, atol=1e-13)
    mono = monodromy_derivative(curv, model.beta, rtol=1e-11, atol=1e-13)
    det_ref = 2.0 - 2.0 * np.cosh(omega * model.beta)
    forman = mono["dtrace"] / det_ref
    return {
        "beta": model.beta,
        "modulus": model.m,
        "sector_ratio": shoot["ratio"],
        "forman_dtrace_over_det": float(forman),
        "relative_difference": abs(shoot["ratio"] - forman) / abs(forman),
        "monodromy_det": mono["det"],
        "monodromy_trace": mono["trace"],
        "translation_endpoint": shoot["translation_endpoint"],
        **counter.as_dict(),
    }


def _analytic_scan():
    rows = []
    for beta in (10.0, 14.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0, 140.0):
        try:
            model = DoubleWell(beta)
        except ValueError:
            continue
        lam = model.lame()["negative"]
        rows.append(
            {
                "beta": model.beta,
                "modulus": model.m,
                "lambda_negative": lam,
                "lambda_asymptotic": separation_asymptotic(model.beta),
                "log10_abs_lambda": float(np.log10(abs(lam))) if lam != 0 else None,
            }
        )
    return rows


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, (np.integer,)):
        obj = int(obj)
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
        return obj
    return obj


def _fmt(value, digits=6):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}e}" if (abs(value) < 1e-3 or abs(value) >= 1e4) else f"{value:.{digits}g}"
    return str(value)


def _report(payload):
    lines = []
    lines.append("# Measured Hill prefactor ratios")
    lines.append("")
    lines.append("These are functional-determinant ratios of one-dimensional fluctuation operators on synthetic orbits. They are not chemical reaction rates.")
    lines.append("")
    lines.append("## Infinite-line kink")
    lines.append("")
    lines.append("Target product `1/24 = 1/(12 ω²)` with `ω² = 2`.")
    lines.append("")
    lines.append("| T | even primed | odd | product |")
    lines.append("|---:|---:|---:|---:|")
    for row in payload["kink"]["rows"]:
        lines.append(
            f"| {row['T']:.0f} | {row['even_primed']:.8f} | {row['odd']:.8f} | {row['product']:.8f} |"
        )
    lines.append("")
    lines.append("## Double-well periodic orbit")
    lines.append("")
    lines.append("Reference operator `-d² + 2`. `accepted` requires Morse index 1, a Galerkin NN eigenvalue within a relative error `1e-3` of the Lamé value, an extrapolation bar under `2e-3`, and agreement with DOP853 within `5e-3` on `log|R|` when that march is still inside a relative error `1e-2` on the separation eigenvalue.")
    lines.append("")
    lines.append("| β | λ_Lamé | λ_DOP853 | λ_Galerkin | DOP853 rel. err. | log\\|R\\| DOP853 | log\\|R\\| transfer | log\\|R\\| Galerkin extrap. | ND Schur σ | Eucl/Schur | accepted |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|")
    for row in payload["double_well"]:
        gal = row["methods"]["chirped_galerkin_schur"]["levels"][-1]
        shoot = row["methods"]["dop853_sectors"]
        trans = row["methods"]["scaled_piecewise_transfer"]
        lines.append(
            "| {beta} | {lam} | {nn} | {tr} | {rel} | {ls} | {lt} | {lg} | {sig} | {eu} | {acc} |".format(
                beta=_fmt(row["beta"], 6),
                lam=_fmt(row["lame"]["negative"]),
                nn=_fmt(shoot["nn_root"]),
                tr=_fmt(gal["sectors"]["NN"]["smallest"]),
                rel=_fmt(row["nn_root_relative_error"]),
                ls=_fmt(shoot["log_abs_ratio"]),
                lt=_fmt(trans["log_abs_ratio"]),
                lg=_fmt(row["methods"]["chirped_galerkin_schur"]["extrapolated_log_abs_ratio"]),
                sig=_fmt(gal["nd_metric_schur"]),
                eu=_fmt(row["methods"]["chirped_galerkin_schur"]["euclidean_over_schur"]),
                acc="yes" if row["accepted"] else "no",
            )
        )
    lines.append("")
    lines.append("## Eckart periodic orbit")
    lines.append("")
    lines.append("Reference frequency `ω_ref = 1` is a normalization, not a reactant well.")
    lines.append("")
    lines.append("| β | EOM residual | log\\|R\\| DOP853 | log\\|R\\| transfer | log\\|R\\| Galerkin | ND Schur σ | NN root | accepted |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|:---|")
    for row in payload["eckart"]:
        lines.append(
            "| {beta} | {eom} | {ls} | {lt} | {lg} | {sig} | {nn} | {acc} |".format(
                beta=_fmt(row["beta"], 6),
                eom=_fmt(row["eom_residual"]),
                ls=_fmt(row["dop853_log_abs_ratio"]),
                lt=_fmt(row["transfer_log_abs_ratio"]),
                lg=_fmt(row["galerkin_log_abs_ratio"]),
                sig=_fmt(row["galerkin_nd_schur"]),
                nn=_fmt(row["dop853_nn_root"]),
                acc="yes" if row["accepted"] else "no",
            )
        )
    lines.append("")
    lines.append("## Negative-mode rejection")
    lines.append("")
    bump = payload["bump"]
    lines.append(
        f"A symmetry-preserving curvature bump of depth {bump['depth']} on the β = {bump['beta']:.4f} double well produced Morse index {bump['morse_index']} and refusal `{bump['refusal']}`."
    )
    lines.append("")
    lines.append("## Diagnostic limits")
    lines.append("")
    for note in payload["limits"]:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    lines.append("Geometry evaluations and Hessian-vector products are tallied separately on every curvature sample. Velocity projections add geometry evaluations and no Hessian-vector products. The constant reference operator adds one of each on the double well (the minimum) and none on the Eckart normalization.")
    lines.append("")
    sample = next(row for row in payload["double_well"] if abs(row["beta"] - 20.0) < 1e-6)
    lines.append(f"Counts for the double-well row at β = {sample['beta']:.4f}:")
    lines.append("")
    lines.append("| method | geometry | Hessian-vector products |")
    lines.append("|---|---:|---:|")
    shoot = sample["methods"]["dop853_sectors"]
    transfer = sample["methods"]["scaled_piecewise_transfer"]
    gal = sample["methods"]["chirped_galerkin_schur"]["levels"][-1]
    naive = sample["methods"]["finite_difference_drop_smallest"]
    for label, block in (
        ("DOP853 sectors", shoot),
        ("scaled piecewise transfer", transfer),
        ("chirped Galerkin, all four degrees", gal),
        ("finite-difference drop", naive),
    ):
        lines.append(f"| {label} | {block['n_geometry']} | {block['n_hvp']} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def _limits(double_rows, analytic):
    notes = []
    trusted = [r for r in double_rows if r["root_trusted"]]
    untrusted = [r for r in double_rows if not r["root_trusted"]]
    shoot_ok = [r for r in double_rows if r["shoot_root_trusted"]]
    shoot_break = None
    seen_good = False
    for row in double_rows:
        if row["shoot_root_trusted"]:
            seen_good = True
        elif seen_good and shoot_break is None:
            shoot_break = row
    if trusted:
        notes.append(
            "The chirped Galerkin NN eigenvalue matches the Lamé separation value to a relative error under 1e-3 through β = {beta:.4f} (relative error {rel:.3e}).".format(
                beta=trusted[-1]["beta"], rel=trusted[-1]["galerkin_root_relative_error"]
            )
        )
    if untrusted:
        notes.append(
            "That Galerkin eigenvalue is no longer under the 1e-3 relative bar at β = {beta:.4f} (relative error {rel:.3e}).".format(
                beta=untrusted[0]["beta"], rel=untrusted[0]["galerkin_root_relative_error"]
            )
        )
    if shoot_ok:
        notes.append(
            "DOP853 shooting matches the same eigenvalue to a relative error under 1e-2 through β = {beta:.4f} (relative error {rel:.3e}).".format(
                beta=shoot_ok[-1]["beta"], rel=shoot_ok[-1]["nn_root_relative_error"]
            )
        )
    if shoot_break is not None:
        notes.append(
            "After that run of successes, forward DOP853 shooting leaves the 1e-2 relative bar at β = {beta:.4f} (relative error {rel:.3e}, translational endpoint {end:.3e}).".format(
                beta=shoot_break["beta"],
                rel=shoot_break["nn_root_relative_error"],
                end=shoot_break["methods"]["dop853_sectors"]["translation_endpoint"],
            )
        )
    # Where naive dropped eigenvalue disagrees in sign or is farther from 0 than the second one
    # while |λ_neg| is smaller than the FD translation noise.
    for row in double_rows:
        naive = row["methods"]["finite_difference_drop_smallest"]
        dropped, second = naive["smallest_two"]
        lam = row["lame"]["negative"]
        if abs(lam) < abs(dropped) and abs(second - lam) < abs(dropped - lam):
            notes.append(
                "At β = {beta:.4f} the finite-difference drop removes {dropped:.3e} and leaves {second:.3e} next to the Lamé value {lam:.3e}. The smallest-magnitude rule has discarded the separation mode.".format(
                    beta=row["beta"], dropped=dropped, second=second, lam=lam
                )
            )
            break
    tracked_fd = []
    lost_fd = None
    for row in double_rows:
        second = row["methods"]["finite_difference_drop_smallest"]["smallest_two"][1]
        lam = row["lame"]["negative"]
        if abs(second - lam) / abs(lam) < 0.25:
            tracked_fd.append(row)
        elif lost_fd is None:
            lost_fd = row
    if tracked_fd and lost_fd is not None:
        notes.append(
            "On the uniform periodic grid the second finite-difference eigenvalue tracks λ_- through β = {beta:.4f}. At β = {lost:.4f} the two smallest grid eigenvalues are {pair} and λ_- = {lam:.3e} is no longer resolved.".format(
                beta=tracked_fd[-1]["beta"],
                lost=lost_fd["beta"],
                pair=lost_fd["methods"]["finite_difference_drop_smallest"]["smallest_two"],
                lam=lost_fd["lame"]["negative"],
            )
        )
    if analytic:
        last = analytic[-1]
        notes.append(
            "The stable algebraic separation eigenvalue remains defined at β = {beta:.4f}: λ = {lam:.6e} (log10|λ| = {logv:.3f}). The asymptotic estimate -96 exp(-ω β/2) is {asym:.6e}.".format(
                beta=last["beta"],
                lam=last["lambda_negative"],
                logv=last["log10_abs_lambda"],
                asym=last["lambda_asymptotic"],
            )
        )
    # Galerkin versus shooting where the forward march is still accurate.
    gaps = []
    transfer_ok = []
    transfer_break = None
    for row in double_rows:
        pack = row["methods"]["chirped_galerkin_schur"]
        shoot_log = row["methods"]["dop853_sectors"]["log_abs_ratio"]
        transfer_log = row["methods"]["scaled_piecewise_transfer"]["log_abs_ratio"]
        if row["shoot_root_trusted"]:
            gaps.append(abs(pack["extrapolated_log_abs_ratio"] - shoot_log))
        if abs(transfer_log - shoot_log) < 1e-2 and row["shoot_root_trusted"]:
            transfer_ok.append(row)
        elif transfer_ok and transfer_break is None:
            transfer_break = (row, abs(transfer_log - shoot_log))
    if gaps:
        notes.append(
            "Where DOP853 is still trusted, its log-ratio and the 1/K-extrapolated chirped Galerkin log-ratio differ by at most {gap:.3e}.".format(
                gap=max(gaps)
            )
        )
    if transfer_ok:
        notes.append(
            "The scaled piecewise transfer agrees with DOP853 to 1e-2 on log|R| through β = {beta:.4f}.".format(
                beta=transfer_ok[-1]["beta"]
            )
        )
    if transfer_break is not None:
        row, gap = transfer_break
        notes.append(
            "At β = {beta:.4f} that transfer and DOP853 differ by {gap:.3e} in log|R|. Freezing W on a fixed step no longer carries the separated kink-antikink tail.".format(
                beta=row["beta"], gap=gap
            )
        )
    notes.append(
        "The uniform second-difference matrix reports two negative eigenvalues on every double-well row in this scan. The translational slot scatters below zero, so that inertia is not the Morse index."
    )
    meaningful = [
        (row["beta"], pack["euclidean_over_schur"])
        for row in double_rows
        for pack in (row["methods"]["chirped_galerkin_schur"],)
        if pack["euclidean_over_schur"] is not None
        and abs(pack["levels"][-1]["nd_metric_schur"]) > 1e-14
    ]
    if meaningful:
        notes.append(
            "While the translation Schur complement is still above 1e-14, the ratio of the ND Euclidean eigenvalue to that Schur complement grows from {a:.3f} at β = {ba:.3f} to {b:.3f} at β = {bb:.3f}. Dropping the smallest coefficient-space eigenvalue is not the metric removal.".format(
                a=meaningful[0][1],
                ba=meaningful[0][0],
                b=meaningful[-1][1],
                bb=meaningful[-1][0],
            )
        )
    return notes


def main(out_dir=None):
    out = Path(out_dir) if out_dir is not None else Path(__file__).resolve().parents[2] / "results"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    kink = kink_convergence()
    mono = _monodromy_check()
    analytic = _analytic_scan()
    # Requests below 2π are rejected; 9 is pulled onto the m=1/2 orbit.
    double_rows = [_double_well_case(b) for b in (9.0, 14.0, 20.0, 30.0, 40.0, 55.0)]
    eckart_rows = [_eckart_case(b) for b in (8.0, 12.0, 18.0)]
    bump = _bump_case()
    limits = _limits(double_rows, analytic)
    payload = {
        "description": "Hill determinant ratios for synthetic instanton fluctuations. Not chemical rates.",
        "kink": kink,
        "monodromy_check": mono,
        "analytic_separation": analytic,
        "double_well": double_rows,
        "eckart": eckart_rows,
        "bump": bump,
        "limits": limits,
        "seconds": time.perf_counter() - started,
    }
    # Machine-readable assertions. A failed check aborts before the report is trusted.
    kink_err = abs(kink["rows"][-1]["product"] - 1.0 / 24.0)
    if kink_err > 1e-7:
        raise AssertionError(f"kink product {kink['rows'][-1]['product']} is not 1/24")
    if mono["relative_difference"] > 1e-6:
        raise AssertionError(f"sector/monodromy relative difference {mono['relative_difference']}")
    if abs(mono["monodromy_det"] - 1.0) > 1e-6:
        raise AssertionError("monodromy determinant left SL(2)")
    if abs(mono["translation_endpoint"]) > 1e-8:
        raise AssertionError("translation endpoint is not numerically zero")
    short = double_rows[0]
    if short["energy_residual"] > 1e-8:
        raise AssertionError("double-well energy residual")
    if not short["accepted"]:
        raise AssertionError(f"short double well refused: {short['refusal']}")
    if any(r["eom_residual"] > 1e-8 for r in eckart_rows):
        raise AssertionError("Eckart equation of motion residual")
    if bump["accepted"] or bump["refusal"] != "extra_negative_mode":
        raise AssertionError(f"bump was not refused: {bump}")
    text = json.dumps(_jsonable(payload), indent=2)
    (out / "measurements.json").write_text(text)
    report = _report(payload)
    (out / "REPORT.md").write_text(report)
    print(report)
    print(f"seconds {payload['seconds']:.2f}")
    print(f"wrote {out / 'measurements.json'}")
    return payload


if __name__ == "__main__":
    main()
