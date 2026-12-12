"""Quarter-period Forman ratio for a symmetric Hill operator.

The orbit curvatures used here have period β/2 and are even about the
barrier (τ = 0) and about the well (τ = β/4). The periodic spectrum is the
union of four Sturm-Liouville spectra on [0, L], L = β/4:

    NN  Neumann at the barrier, Neumann at the well
    ND  Neumann at the barrier, Dirichlet at the well   (translation mode)
    DN  Dirichlet at the barrier, Neumann at the well
    DD  Dirichlet at the barrier, Dirichlet at the well

Gel'fand-Yaglom endpoint values, with the ND zero mode replaced by its
λ-derivative, multiply to the Forman ratio against a constant reference
-d² + ω_ref². At the m = 1/2 double-well orbit this product equals
∂_λ tr(M) / (2 - 2 cosh(β ω_ref)), where M is the full-period monodromy.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def _reference_ends(length, mu):
    """(ψ, ψ') at τ = L for Neumann-left and Dirichlet-left, W = μ²."""
    c = np.cosh(mu * length)
    s = np.sinh(mu * length)
    neu = (c, mu * s)
    diric = (s / mu, c)
    return neu, diric


def _shoot(curvature, length, lam, left, rtol, atol):
    def rhs(t, y):
        psi, dpsi, eta, deta = y
        w = float(curvature(float(t)))
        return [dpsi, (w - lam) * psi, deta, (w - lam) * eta - psi]

    y0 = [1.0, 0.0, 0.0, 0.0] if left == "N" else [0.0, 1.0, 0.0, 0.0]
    sol = solve_ivp(
        rhs,
        (0.0, float(length)),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1], int(sol.nfev)


def _piecewise_state(curvature, length, lam, y0, step):
    """Scaled piecewise-constant transfer of (ψ, ψ').

    On each step the curvature is frozen at the midpoint and the 2×2
    transfer is the exact hyperbolic/trigonometric matrix. The state is
    rescaled whenever it leaves [1e-6, 1e6], and the logarithm of the
    scale is accumulated. That is the stabilized transfer used here.
    """
    psi, dpsi = float(y0[0]), float(y0[1])
    log_scale = 0.0
    t = 0.0
    length = float(length)
    step = float(step)
    n_hvp = 0
    while t < length - 1e-15:
        dt = min(step, length - t)
        w = float(curvature(t + 0.5 * dt))
        n_hvp += 1
        q = w - lam
        if q > 0.0:
            mu = np.sqrt(q)
            ch = np.cosh(mu * dt)
            sh = np.sinh(mu * dt)
            psi2 = ch * psi + (sh / mu) * dpsi
            dpsi2 = mu * sh * psi + ch * dpsi
        elif q < 0.0:
            mu = np.sqrt(-q)
            cs = np.cos(mu * dt)
            sn = np.sin(mu * dt)
            psi2 = cs * psi + (sn / mu) * dpsi
            dpsi2 = -mu * sn * psi + cs * dpsi
        else:
            psi2 = psi + dt * dpsi
            dpsi2 = dpsi
        psi, dpsi = psi2, dpsi2
        t += dt
        mag = max(abs(psi), abs(dpsi), 1e-300)
        if mag > 1e6 or mag < 1e-6:
            psi /= mag
            dpsi /= mag
            log_scale += float(np.log(mag))
    return psi, dpsi, log_scale, n_hvp


def _restore(scaled, log_scale):
    log_abs = log_scale + float(np.log(abs(scaled) + 1e-300))
    sign = 0.0 if scaled == 0.0 else float(np.sign(scaled))
    if log_abs > 700.0:
        value = sign * np.inf
    elif sign == 0.0 or log_abs < -740.0:
        value = 0.0
    else:
        value = sign * float(np.exp(log_abs))
    return value, sign, log_abs


def shoot_ratio(curvature, beta, omega_ref, rtol=1e-10, atol=1e-12, nd_eps=1e-5):
    """Signed Forman ratio and the NN characteristic root from DOP853."""
    length = 0.5 * float(beta) / 2.0  # β/4
    mu = float(omega_ref)
    y_n, n_n = _shoot(curvature, length, 0.0, "N", rtol, atol)
    y_d, n_d = _shoot(curvature, length, 0.0, "D", rtol, atol)
    # ψ'_NN(ε) for the Newton step on the soft NN root, and a polish.
    y_eps, n_eps = _shoot(curvature, length, nd_eps, "N", rtol, atol)
    f0 = float(y_n[1])
    df = (float(y_eps[1]) - f0) / nd_eps
    lam = -f0 / df if df != 0.0 else np.nan
    y_root, n_root = _shoot(curvature, length, float(lam), "N", rtol, atol)
    f_root = float(y_root[1])
    prev_lam, prev_f = 0.0, f0
    for _ in range(5):
        if not np.isfinite(f_root) or f_root == prev_f:
            break
        lam2 = lam - f_root * (lam - prev_lam) / (f_root - prev_f)
        y2, n2 = _shoot(curvature, length, float(lam2), "N", rtol, atol)
        n_root += n2
        prev_lam, prev_f = lam, f_root
        lam, f_root = float(lam2), float(y2[1])
        if abs(f_root) <= 1e-8 * max(abs(f0), 1e-30):
            break
    neu_ref, dir_ref = _reference_ends(length, mu)
    num = {
        "ND": -float(y_n[2]),
        "NN": float(y_n[1]),
        "DD": float(y_d[0]),
        "DN": float(y_d[1]),
    }
    den = {"ND": neu_ref[0], "NN": neu_ref[1], "DD": dir_ref[0], "DN": dir_ref[1]}
    ratio, log_abs, sign = _product_ratio(num, den)
    return {
        "method": "dop853_sectors",
        "ratio": ratio,
        "log_abs_ratio": log_abs,
        "sign": sign,
        "translation_endpoint": float(y_n[0]),
        "nn_root": float(lam),
        "nn_root_residual": float(f_root),
        "sector_numerators": num,
        "nfev": int(n_n + n_d + n_eps + n_root),
        "rtol": rtol,
    }


def transfer_ratio(curvature, beta, omega_ref, step=0.002, nd_eps=1e-5):
    """Same ratio from the scaled piecewise-constant transfer."""
    length = float(beta) / 4.0
    mu = float(omega_ref)

    def march(left, lam):
        y0 = (1.0, 0.0) if left == "N" else (0.0, 1.0)
        psi, dpsi, log_s, n_hvp = _piecewise_state(curvature, length, lam, y0, step)
        pv, ps, pl = _restore(psi, log_s)
        dv, ds, dl = _restore(dpsi, log_s)
        return {"psi": pv, "dpsi": dv, "n_hvp": n_hvp, "log_psi": pl, "log_dpsi": dl, "sign_psi": ps, "sign_dpsi": ds}

    neu0 = march("N", 0.0)
    dir0 = march("D", 0.0)
    neu_eps = march("N", nd_eps)
    # ND numerator is -∂_λ ψ(L). Finite difference of the restored value.
    d_nd = (neu_eps["psi"] - neu0["psi"]) / nd_eps
    # NN root, one Newton step from λ = 0 (accurate once the root is isolated).
    d_nn = (neu_eps["dpsi"] - neu0["dpsi"]) / nd_eps
    lam = -neu0["dpsi"] / d_nn if d_nn != 0.0 else np.nan
    neu_root = march("N", float(lam))
    f_root = neu_root["dpsi"]
    extra = neu_root["n_hvp"]
    prev_lam, prev_f = 0.0, neu0["dpsi"]
    for _ in range(5):
        if not np.isfinite(f_root) or f_root == prev_f:
            break
        lam2 = lam - f_root * (lam - prev_lam) / (f_root - prev_f)
        neu2 = march("N", float(lam2))
        extra += neu2["n_hvp"]
        prev_lam, prev_f = lam, f_root
        lam, f_root = float(lam2), neu2["dpsi"]
        if abs(f_root) <= 1e-8 * max(abs(neu0["dpsi"]), 1e-30):
            break
    neu_ref, dir_ref = _reference_ends(length, float(omega_ref))
    num = {"ND": -d_nd, "NN": neu0["dpsi"], "DD": dir0["psi"], "DN": dir0["dpsi"]}
    den = {"ND": neu_ref[0], "NN": neu_ref[1], "DD": dir_ref[0], "DN": dir_ref[1]}
    ratio, log_abs, sign = _product_ratio(num, den)
    n_hvp = neu0["n_hvp"] + dir0["n_hvp"] + neu_eps["n_hvp"] + neu_root["n_hvp"] + extra
    return {
        "method": "scaled_piecewise_transfer",
        "step": step,
        "ratio": ratio,
        "log_abs_ratio": log_abs,
        "sign": sign,
        "translation_endpoint": neu0["psi"],
        "nn_root": float(lam),
        "nn_root_residual": float(f_root),
        "sector_numerators": num,
        "nfev": int(n_hvp),
    }


def _product_ratio(num, den):
    log_abs = 0.0
    sign = 1
    for key in ("ND", "NN", "DD", "DN"):
        n = float(num[key])
        d = float(den[key])
        if n == 0.0 or d == 0.0 or not np.isfinite(n) or not np.isfinite(d):
            return np.nan, np.nan, 0
        sign *= int(np.sign(n) * np.sign(d))
        log_abs += float(np.log(abs(n)) - np.log(abs(d)))
    ratio = sign * float(np.exp(log_abs)) if abs(log_abs) < 700.0 else sign * np.inf
    return ratio, log_abs, sign


def monodromy_derivative(curvature, beta, rtol=1e-10, atol=1e-12):
    """∂_λ tr M at λ = 0 for the full-period fundamental matrix."""

    def rhs(t, y):
        a, ap, b, bp, da, dap, db, dbp = y
        w = float(curvature(float(t)))
        return [
            ap, w * a,
            bp, w * b,
            dap, w * da - a,
            dbp, w * db - b,
        ]

    y0 = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    sol = solve_ivp(rhs, (0.0, float(beta)), y0, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    a, ap, b, bp, da, dap, db, dbp = sol.y[:, -1]
    tr = float(a + bp)
    dtr = float(da + dbp)
    det = float(a * bp - ap * b)
    return {"trace": tr, "dtrace": dtr, "det": det, "nfev": int(sol.nfev)}
