"""Chirped cosine/sine Galerkin Hill matrix in the physical metric.

The quarter period is the image of φ ∈ [0, π] under the arcsinh-type map

    τ(φ) = L sinh(α φ) / sinh(α π),

which clusters nodes at the barrier φ = 0. α → 0 is the uniform map.
Basis functions are the cosines or sines of φ that match each sector's
boundary conditions. The Gram matrix G_kl = ∫ ψ_k ψ_l dτ is the physical
L2 metric; the stiffness A is the weak form of -d²/dτ² + W.

Generalized eigenvalues are those of H = L^{-1} A L^{-T}, G = L L^T.
The translation mode is the velocity, normalized in this metric. Its
complement determinant is the bordered determinant

    det [ H , û ; û^T , 0 ] = - det(H_⊥),

and the projected Schur complement σ is the last unknown of
B [z; a] = e_last, with σ = -a. Removing û by this border is not the same
as dividing by the smallest Euclidean eigenvalue of A.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.linalg import slogdet
from scipy.linalg import cho_factor, cho_solve, solve_triangular


def fit_alpha(length, kink_width=3.0):
    """Choose α so τ(π/2) sits near the kink width, or 0 if the kink fills L."""
    target = min(0.48, max(0.12, float(kink_width) / float(length)))
    if target >= 0.49:
        return 0.0
    lo, hi = 0.0, 12.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        frac = np.sinh(mid * np.pi / 2.0) / np.sinh(mid * np.pi)
        if frac > target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _quadrature(length, alpha, nq):
    xi, w = leggauss(nq)
    phi = (xi + 1.0) * (np.pi / 2.0)
    weight = w * (np.pi / 2.0)
    if alpha < 1e-8:
        tau = length * phi / np.pi
        dtau = np.full_like(phi, length / np.pi)
    else:
        scale = np.sinh(alpha * np.pi)
        tau = length * np.sinh(alpha * phi) / scale
        dtau = length * alpha * np.cosh(alpha * phi) / scale
    return phi, weight, tau, dtau


def _basis(phi, kind, k_count):
    k = np.arange(k_count, dtype=float)
    if kind == "NN":
        freq = k
        values = np.cos(phi[:, None] * freq[None, :])
        dphi = -freq[None, :] * np.sin(phi[:, None] * freq[None, :])
    elif kind == "ND":
        freq = k + 0.5
        values = np.cos(phi[:, None] * freq[None, :])
        dphi = -freq[None, :] * np.sin(phi[:, None] * freq[None, :])
    elif kind == "DN":
        freq = k + 0.5
        values = np.sin(phi[:, None] * freq[None, :])
        dphi = freq[None, :] * np.cos(phi[:, None] * freq[None, :])
    elif kind == "DD":
        freq = k + 1.0
        values = np.sin(phi[:, None] * freq[None, :])
        dphi = freq[None, :] * np.cos(phi[:, None] * freq[None, :])
    else:
        raise ValueError(kind)
    return values, dphi


def _assemble(curvature, velocity, length, kind, k_count, alpha, nq):
    phi, weight, tau, dtau = _quadrature(length, alpha, nq)
    values, dphi = _basis(phi, kind, k_count)
    dtau_safe = np.maximum(dtau, 1e-300)
    d_dtau = dphi / dtau_safe[:, None]
    w_phys = weight * dtau
    curv = np.asarray(curvature(tau), dtype=float)
    gram = (values * w_phys[:, None]).T @ values
    kinetic = (d_dtau * w_phys[:, None]).T @ d_dtau
    potential = (values * (curv * w_phys)[:, None]).T @ values
    stiffness = kinetic + potential
    vel = None
    if velocity is not None and kind == "ND":
        v = np.asarray(velocity(tau), dtype=float)
        rhs = values.T @ (v * w_phys)
        vel = rhs
    return stiffness, gram, kinetic, vel, int(tau.size)


def _metric_factor(stiffness, gram):
    chol = cho_factor(gram, lower=True, check_finite=False)
    eye = np.eye(gram.shape[0])
    gram_inv = cho_solve(chol, eye, check_finite=False)
    # H = L^{-1} A L^{-T}. Build L from the Cholesky factor.
    lower = chol[0]
    y = solve_triangular(lower, stiffness, lower=True, check_finite=False)
    h = solve_triangular(lower, y.T, lower=True, check_finite=False).T
    return 0.5 * (h + h.T), lower, gram_inv


def _border_schur(h, u_coeff, lower, gram):
    """Physical-metric border of û and the explicit Schur complement σ = -a."""
    coeff = cho_solve((lower, True), u_coeff, check_finite=False)
    # û = L^T c / ||L^T c||, and c solves G c = rhs, so L L^T c = rhs,
    # L^T c = L^{-1} rhs. rhs was stored as u_coeff.
    lt_c = solve_triangular(lower, u_coeff, lower=True, check_finite=False)
    norm = float(np.linalg.norm(lt_c))
    if not np.isfinite(norm) or norm == 0.0:
        raise RuntimeError("translation mode has zero physical norm")
    uhat = lt_c / norm
    n = h.shape[0]
    bordered = np.zeros((n + 1, n + 1))
    bordered[:n, :n] = h
    bordered[:n, n] = uhat
    bordered[n, :n] = uhat
    sign_b, logdet_b = slogdet(bordered)
    # det(B) = -det(H_⊥). Solve B [z; a] = e_last ⇒ σ = -a.
    rhs = np.zeros(n + 1)
    rhs[-1] = 1.0
    sol = np.linalg.solve(bordered, rhs)
    sigma = float(-sol[-1])
    sign_prime = -int(np.sign(sign_b)) if sign_b != 0 else 0
    return {
        "log_abs_det_prime": float(logdet_b),
        "sign_prime": sign_prime,
        "schur": sigma,
        "coefficient_norm": norm,
        "projected_coefficients": coeff,
    }


def _full_det(h):
    sign, logdet = slogdet(h)
    evals = np.linalg.eigvalsh(h)
    return {
        "log_abs_det": float(logdet),
        "sign": int(np.sign(sign)) if sign != 0 else 0,
        "eigenvalues": evals,
    }


def sector_matrices(curvature, velocity, length, omega_ref, k_count, alpha=None, nq=None):
    """Four-sector chirped Galerkin ratio against W = ω_ref²."""
    if alpha is None:
        alpha = fit_alpha(length)
    if nq is None:
        nq = max(8 * k_count, 64)
    sectors = {}
    n_nodes = 0
    nd_pack = None
    for kind in ("NN", "ND", "DN", "DD"):
        stiff, gram, kinetic, vel, n_loc = _assemble(
            curvature, velocity, length, kind, k_count, alpha, nq
        )
        n_nodes += n_loc
        if kind == "ND":
            nd_pack = (stiff, gram, kinetic, vel)
        h, lower, _ = _metric_factor(stiff, gram)
        # Reference uses the same kinetic form and Gram, W replaced by ω².
        stiff_ref = kinetic + (omega_ref**2) * gram
        h_ref, _, _ = _metric_factor(stiff_ref, gram)
        ref = _full_det(h_ref)
        if kind == "ND":
            bordered = _border_schur(h, vel, lower, gram)
            sectors[kind] = {
                "log_abs_det": bordered["log_abs_det_prime"],
                "sign": bordered["sign_prime"],
                "schur": bordered["schur"],
                "eigenvalues": np.linalg.eigvalsh(h),
                "removed": "translation",
            }
        else:
            full = _full_det(h)
            sectors[kind] = {
                "log_abs_det": full["log_abs_det"],
                "sign": full["sign"],
                "schur": None,
                "eigenvalues": full["eigenvalues"],
                "removed": None,
            }
        sectors[kind]["log_abs_det_ref"] = ref["log_abs_det"]
        sectors[kind]["sign_ref"] = ref["sign"]
        sectors[kind]["log_abs_ratio"] = sectors[kind]["log_abs_det"] - ref["log_abs_det"]
        sectors[kind]["sign_ratio"] = int(sectors[kind]["sign"] * ref["sign"])
    log_abs = sum(sectors[k]["log_abs_ratio"] for k in sectors)
    sign = 1
    for key in sectors:
        sign *= sectors[key]["sign_ratio"]
    # Euclidean drop of the smallest-magnitude coefficient-space eigenvalue of A,
    # in the ND sector only, recorded as a diagnostic against the metric Schur.
    stiff, gram, kinetic, _vel = nd_pack
    eucl = np.linalg.eigvalsh(0.5 * (stiff + stiff.T))
    order = np.argsort(np.abs(eucl))
    dropped = float(eucl[order[0]])
    # det(A)/dropped versus det(A_ref), ignoring the metric. Same UV basis.
    sign_a, log_a = slogdet(0.5 * (stiff + stiff.T))
    stiff_ref = kinetic + (omega_ref**2) * gram
    sign_r, log_r = slogdet(0.5 * (stiff_ref + stiff_ref.T))
    if dropped == 0.0:
        eucl_log = np.nan
    else:
        eucl_log = float(log_a - np.log(abs(dropped)) - log_r)
    return {
        "method": "chirped_galerkin_schur",
        "k_count": int(k_count),
        "alpha": float(alpha),
        "n_quadrature_per_sector": int(nq),
        "n_curvature_samples": int(n_nodes),
        "log_abs_ratio": float(log_abs),
        "sign": int(sign),
        "sectors": {
            key: {
                "log_abs_ratio": float(sectors[key]["log_abs_ratio"]),
                "sign_ratio": int(sectors[key]["sign_ratio"]),
                "schur": sectors[key]["schur"],
                "eigenvalues_head": [float(v) for v in sectors[key]["eigenvalues"][:4]],
                "n_below_1e-3": int(np.sum(sectors[key]["eigenvalues"] < -1e-3)),
                "n_below_1e-5": int(np.sum(sectors[key]["eigenvalues"] < -1e-5)),
                "smallest": float(sectors[key]["eigenvalues"][0]),
            }
            for key in ("NN", "ND", "DN", "DD")
        },
        "nd_euclidean_drop": dropped,
        "nd_euclidean_log_abs_ratio": eucl_log,
        "nd_metric_schur": sectors["ND"]["schur"],
    }
