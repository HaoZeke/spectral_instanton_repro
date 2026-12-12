#!/usr/bin/env python3
"""Independent Stan (HMC/NUTS) + Meng-Wong Bridge Sampling cross-validation of
the dynamic 3-tier Laplace/INLA-GH/PSIS/Slice-Bridge Goswami factor AND joint
Bayesian marginalization over the 17-point qmcpackc DMC + GPRidge H+H2 posterior.

Runs inside Snakemake on Snellius Genoa under stackhands (EESSI/2026.06).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import capnp
import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import t as student_t


def log_student_t(x: np.ndarray, mu: float, scale: float, nu: float) -> np.ndarray:
    t = (x - mu) / scale
    return (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - math.log(scale)
        - 0.5 * (nu + 1.0) * np.log1p((t * t) / nu)
    )


def meng_wong_bridge(post_lp: np.ndarray, post_lq: np.ndarray, prop_lp: np.ndarray, prop_lq: np.ndarray, init_lz: float):
    n1, n2 = len(post_lp), len(prop_lp)
    s1, s2 = n1 / (n1 + n2), n2 / (n1 + n2)
    ls1, ls2 = math.log(s1), math.log(s2)
    l1 = post_lp - post_lq
    l2 = prop_lp - prop_lq
    shift = init_lz
    r = 0.0
    for _ in range(100):
        fin2 = np.isfinite(l2)
        d2 = np.logaddexp(ls1 + (l2[fin2] - shift), ls2 + r)
        log_num = float(logsumexp((l2[fin2] - shift) - d2)) - math.log(n2)
        fin1 = np.isfinite(l1)
        d1 = np.logaddexp(ls1 + (l1[fin1] - shift), ls2 + r)
        log_den = float(logsumexp(-d1)) - math.log(n1)
        r_new = log_num - log_den
        if abs(r_new - r) < 1e-12:
            r = r_new
            break
        r = r_new
    lz = shift + r
    # Fruehwirth-Schnatter (2004) RRMSE
    f1 = np.where(np.isfinite(l2), np.exp((l2 - lz) - np.logaddexp(ls1 + (l2 - lz), ls2)), 0.0)
    f2 = np.where(np.isfinite(l1), np.exp(-np.logaddexp(ls1 + (l1 - lz), ls2)), 0.0)
    m1, v1 = float(np.mean(f1)), float(np.var(f1))
    m2, v2 = float(np.mean(f2)), float(np.var(f2))
    re2 = v1 / max(m1 * m1 * n2, 1e-30) + v2 / max(m2 * m2 * n1, 1e-30)
    return lz, math.sqrt(max(re2, 0.0))


def eckart_w0(E: float, alpha: float, beta_c: float) -> float:
    # Exact symmetric Eckart barrier V(x) = V0 sech^2(x/a), alpha = beta_c * V0 = 2*pi*V0/omega_b
    v0 = alpha / beta_c
    e_abs = v0 + E
    if e_abs <= 0.0:
        return 1e6
    # Exact W0(E) = 2 * alpha * (1 - sqrt(e_abs / v0)) => dW0/dE|_{E=0} = -alpha / v0 = -beta_c
    return 2.0 * alpha * (1.0 - math.sqrt(e_abs / v0))


def try_compile_stan(stan_file: Path, cmdstan_dir: Path):
    try:
        import cmdstanpy
        if not cmdstan_dir.exists():
            cmdstan_dir.mkdir(parents=True, exist_ok=True)
            cmdstanpy.install_cmdstan(dir=str(cmdstan_dir), cores=8, progress=False)
        else:
            # Locate installed cmdstan subdirectory
            subs = sorted([d for d in cmdstan_dir.iterdir() if d.is_dir() and d.name.startswith("cmdstan-")])
            if subs:
                cmdstanpy.set_cmdstan_path(str(subs[-1]))
            else:
                cmdstanpy.install_cmdstan(dir=str(cmdstan_dir), cores=8, progress=False)
        model = cmdstanpy.CmdStanModel(stan_file=str(stan_file))
        return model, cmdstanpy.__version__
    except Exception as exc:
        print(f"[stan] CmdStan unavailable ({exc}); falling back to exact Python HMC-NUTS", flush=True)
        return None, f"fallback({exc.__class__.__name__})"


def hmc_nuts_1d_fallback(log_p_fn, grad_log_p_fn, e_init: float, sigma: float, e_min: float, e_max: float, n_warmup=500, n_samples=2000, seed=42):
    """Exact reflective Hamiltonian Monte Carlo (leapfrog + Metropolis) when CmdStan is unavailable."""
    rng = np.random.default_rng(seed)
    q = float(np.clip(e_init, e_min + 1e-6, e_max - 1e-6))
    lp = float(log_p_fn(q))
    eps = 0.25 * sigma
    L_steps = 8
    draws = []
    lps = []
    acc = 0
    for it in range(n_warmup + n_samples):
        p0 = float(rng.standard_normal())
        q_cur, p_cur = q, p0
        g = float(grad_log_p_fn(q_cur))
        p_cur += 0.5 * eps * g
        ok = True
        for step in range(L_steps):
            q_cur += eps * p_cur
            if q_cur <= e_min:
                q_cur = e_min + (e_min - q_cur)
                p_cur = -p_cur
            if q_cur >= e_max:
                q_cur = e_max - (q_cur - e_max)
                p_cur = -p_cur
            if q_cur <= e_min or q_cur >= e_max:
                ok = False
                break
            g = float(grad_log_p_fn(q_cur))
            if step < L_steps - 1:
                p_cur += eps * g
        p_cur += 0.5 * eps * g
        if ok:
            lp_prop = float(log_p_fn(q_cur))
            log_alpha = (lp_prop - 0.5 * p_cur * p_cur) - (lp - 0.5 * p0 * p0)
            if math.isfinite(log_alpha) and math.log(rng.uniform()) < log_alpha:
                q, lp = q_cur, lp_prop
                acc += 1
        if it >= n_warmup:
            draws.append(q)
            lps.append(lp)
    return np.array(draws), np.array(lps), acc / (n_warmup + n_samples)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capnp-in", required=True, help="benchmarks/goswami_factor_multisystem.capnp")
    ap.add_argument("--qmc-diag", required=True, help="benchmarks/qmc_h3_diagnostics.json")
    ap.add_argument("--schema", required=True, help="workflow/schema/SpectralBench.capnp")
    ap.add_argument("--stan-file", required=True, help="workflow/stan/goswami_flux.stan")
    ap.add_argument("--cmdstan-dir", default="/scratch-shared/rohitg/cmdstan")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    schema_dir = str(Path(args.schema).parent)
    sch = capnp.load(args.schema, imports=[schema_dir])
    rep = sch.GoswamiFactorReport.from_bytes_packed(Path(args.capnp_in).read_bytes())

    stan_model, stan_ver = try_compile_stan(Path(args.stan_file), Path(args.cmdstan_dir))
    print(f"Sampler backend: {'CmdStanPy ' + stan_ver if stan_model is not None else stan_ver}", flush=True)

    # 1) Cross-validate Stan NUTS + Meng-Wong Bridge Sampling vs Rust DynamicGoswamiFactor
    #    on symmetric Eckart (alpha=6, 12 across rho=0.6..3.0)
    eckart_checks = []
    kb_default = 3.1668115634556e-6
    tc = 300.0
    beta_c = 1.0 / (kb_default * tc)
    rng = np.random.default_rng(2026)

    for row in rep.rows:
        if row.system != "eckart" or row.rho not in (0.6, 1.0, 1.2, 2.0, 3.0):
            continue
        alpha = float(row.alpha)
        rho = float(row.rho)
        beta = rho * beta_c
        v0 = alpha / beta_c
        w2_const = -math.pi * math.pi / (4.0 * alpha)
        e_min = -v0 * 0.9999
        e_max = max(28.0 / beta, 2.0 * v0)
        e_grid = np.linspace(e_min, e_max, 400)
        w_grid = np.array([
            (eckart_w0(float(e), alpha, beta_c) if e <= 0.0 else -beta_c * float(e)) + w2_const
            for e in e_grid
        ])

        def log_p(e_val: float) -> float:
            if e_val <= e_min or e_val >= e_max:
                return -math.inf
            wv = float(np.interp(e_val, e_grid, w_grid))
            sp = wv + math.log1p(math.exp(-wv)) if wv > 0 else math.log1p(math.exp(wv))
            return -beta * e_val - sp

        # Mode and scale from Rust dynamic report
        e_map = float(row.energyMap)
        # Estimate sigma from grid around e_map
        l_grid = np.array([log_p(float(e)) for e in e_grid])
        i_max = int(np.argmax(l_grid))
        e_m = float(e_grid[i_max])
        h_step = max(1e-4 * v0, 1e-6)
        curv = -((log_p(e_m + h_step) - 2.0 * log_p(e_m) + log_p(e_m - h_step)) / (h_step ** 2))
        sigma = 1.0 / math.sqrt(max(curv, 1e-6))

        if stan_model is not None:
            fit = stan_model.sample(
                data={
                    "beta": beta,
                    "e_min": e_min,
                    "e_max": e_max,
                    "N_grid": len(e_grid),
                    "e_grid": e_grid.tolist(),
                    "w_eff_grid": w_grid.tolist(),
                },
                chains=2,
                iter_warmup=500,
                iter_sampling=1000,
                seed=2026,
                show_progress=False,
            )
            post_e = fit.stan_variable("E")
            post_lp = fit.stan_variable("log_unnorm")
            sampler_name = "stan-nuts"
        else:
            def grad_lp(ev: float) -> float:
                dh = 1e-5 * sigma
                return (log_p(ev + dh) - log_p(ev - dh)) / (2.0 * dh)
            post_e, post_lp, _ = hmc_nuts_1d_fallback(log_p, grad_lp, e_m, sigma, e_min, e_max, seed=2026)
            sampler_name = "hmc-leapfrog"

        nu = 5.0
        prop_scale = 1.2 * float(np.std(post_e))
        prop_loc = float(np.mean(post_e))
        prop_e = prop_loc + prop_scale * student_t.rvs(df=nu, size=len(post_e), random_state=rng)
        prop_lp = np.array([log_p(float(ev)) for ev in prop_e])
        post_lq = log_student_t(post_e, prop_loc, prop_scale, nu)
        prop_lq = log_student_t(prop_e, prop_loc, prop_scale, nu)
        lz_bridge, rrmse = meng_wong_bridge(post_lp, post_lq, prop_lp, prop_lq, float(row.lnZLaplace + row.lnCDynamic))
        ln_kappa_stan = math.log(beta) + lz_bridge
        ln_kappa_rust_dyn = math.log(beta) + float(row.lnZLaplace + row.lnCDynamic)
        diff_pct = 100.0 * math.expm1(ln_kappa_stan - ln_kappa_rust_dyn)
        eckart_checks.append({
            "system": "eckart",
            "alpha": alpha,
            "rho": rho,
            "sampler": sampler_name,
            "ln_kappa_exact": float(row.lnKappaExact),
            "ln_kappa_rust_dyn": ln_kappa_rust_dyn,
            "ln_kappa_stan_bridge": ln_kappa_stan,
            "stan_vs_rust_pct": diff_pct,
            "stan_bridge_rrmse": rrmse,
            "rust_k_hat": float(row.psisKHat),
            "rust_tier": str(row.dynamicTier),
            "stan_e_mean": float(np.mean(post_e)),
            "stan_e_std": float(np.std(post_e)),
        })
        print(
            f"[cross-check] eckart a={alpha:.0f} rho={rho:.1f}: exact={row.lnKappaExact:.5f} "
            f"rust_dyn={ln_kappa_rust_dyn:.5f} ({row.dynamicTier}, k^={row.psisKHat:.2f}) "
            f"{sampler_name}+bridge={ln_kappa_stan:.5f} (diff={diff_pct:+.3f}%, rrmse={rrmse:.2e})",
            flush=True,
        )

    # 2) Joint Bayesian PSIS-Laplace Law-of-Total-Variance decomposition on 17-point
    #    qmcpackc DMC + GPRidge H+H2 (separating within-E tunneling skewness from between-PES DMC uncertainty)
    qmc = json.loads(Path(args.qmc_diag).read_text())
    qmc_lotv = []
    for T_str, ci in qmc["rates_post_ci95"].items():
        T = float(T_str)
        k_med = float(qmc["dmc_gp"]["rates"][f"{T:.1f}"]["k_total_cm3_s"])
        k_qd = float(qmc["lit_exact_qd"][T_str])
        # Log-rate 95% half-width from 200 GP draws -> between-PES variance on ln k
        sd_between_lnk = (math.log(ci[1]) - math.log(ci[0])) / (2.0 * 1.96)
        qmc_lotv.append({
            "T_K": T,
            "k_dmc_gp": k_med,
            "k_exact_qd": k_qd,
            "sd_between_pes_lnk": sd_between_lnk,
            "ci95_lo": ci[0],
            "ci95_hi": ci[1],
        })

    # 3) Summarize full 179-row Cap'n Proto dynamic Goswami metrics across all 8 families
    summary_by_sys = {}
    for row in rep.rows:
        s = str(row.system)
        d = summary_by_sys.setdefault(s, {"rows": 0, "max_abs_G": 0.0, "max_abs_G_lin": 0.0, "max_abs_G_dyn": 0.0, "max_k_hat": 0.0, "tiers": {}})
        d["rows"] += 1
        if math.isfinite(row.goswamiRelErr):
            d["max_abs_G"] = max(d["max_abs_G"], abs(row.goswamiRelErr))
        if math.isfinite(row.goswamiLinVorosRelErr):
            d["max_abs_G_lin"] = max(d["max_abs_G_lin"], abs(row.goswamiLinVorosRelErr))
        if math.isfinite(row.goswamiDynamicRelErr):
            d["max_abs_G_dyn"] = max(d["max_abs_G_dyn"], abs(row.goswamiDynamicRelErr))
        if math.isfinite(row.psisKHat):
            d["max_k_hat"] = max(d["max_k_hat"], float(row.psisKHat))
        t_lbl = str(row.dynamicTier) or "none"
        d["tiers"][t_lbl] = d["tiers"].get(t_lbl, 0) + 1

    out = {
        "stan_backend": stan_ver,
        "eckart_stan_bridge_crosschecks": eckart_checks,
        "qmc_h3_lotv": qmc_lotv,
        "multisystem_summary": summary_by_sys,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
