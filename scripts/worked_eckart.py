#!/usr/bin/env python3
"""Worked one-dimensional example: the symmetric Eckart barrier.

V(x) = V0 sech^2(x/a), hbar = 1, V0 = 1, a = 1, alpha = 2 pi V0 / omega_b = 12,
the parameters of the Eckart rows of Table 3. At b = beta/beta_c > 1 the
periodic orbit, its action, and the tunneling factor are closed forms:

    x(theta) = a asinh(rho cos theta),  rho = sqrt(b^2 - 1),  theta = 2 pi tau / beta
    kappa    = 2 sqrt(pi alpha / b) exp(alpha (b - 1)^2 / b)

The script solves the same orbit with K cosines on the Clenshaw-Curtis grid,
takes the Hill determinant of its Jacobi operator, and runs the bead ladder,
so every curve in the worked-example figure is measured against the closed
form. One command:

    pixi run smoke

On one thread the record is bit-reproducible; the Hill determinant at the
largest window sits at the roundoff floor, where a threaded reduction
changes the last digits.

Every size below follows from the decay rate eta of the closed-form orbit:
the orbit, V'(x(theta)) and V''(x(theta)) are analytic in the strip
|Im theta| < eta, so their cosine coefficients fall as exp(-eta k), and a
rule that aliases index k onto index n - k is exact to eps once
eta (n - k) >= ln(1/eps).
"""
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "checks" / "worked-eckart.json"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
sys.path.insert(0, str(ROOT / "scripts" / "si" / "src"))
from hoststamp import begin, finish, git_head  # noqa: E402

V0 = 1.0
A = 1.0
ALPHA = 12.0
B_RATIO = 2.0
OMEGA_B = 2.0 * math.pi * V0 / ALPHA
MASS = 2.0 * V0 / (OMEGA_B**2 * A**2)
BETA_C = 2.0 * math.pi / OMEGA_B
BETA = B_RATIO * BETA_C
RHO = math.sqrt(B_RATIO**2 - 1.0)
ETA = math.asinh(1.0 / RHO)
EPS = float(np.finfo(np.float64).eps)
LN_INV_EPS = -math.log(EPS)
# The bar of the manuscript, LN_KAPPA_TARGET in scripts/si/src/hill.py.
TOL = 1e-7
# Exact cosines kept: the last one is eps times the first.
K_EXACT = math.ceil(LN_INV_EPS / ETA)
# The action error of K cosines falls as exp(-2 eta K); this K puts it at eps.
K_CONV = math.ceil(LN_INV_EPS / (2.0 * ETA))
# Nodes of the rule on which an orbit is judged: index K_EXACT - 1 aliases
# onto 2 FINE - (K_EXACT - 1), which the decay puts below eps.
FINE = math.ceil(0.5 * (K_EXACT - 1 + LN_INV_EPS / ETA))
# Sampling of the three convergence curves of the figure.
K_SCAN = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
HILL_SCAN = (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
BEAD_SCAN = (16, 32, 64, 128, 256, 512, 1024, 2048)


def potential(x):
    return V0 / np.cosh(x / A) ** 2


def force_term(x):
    """dV/dx."""
    s = 1.0 / np.cosh(x / A) ** 2
    return -2.0 * V0 / A * s * np.tanh(x / A)


def curvature(x):
    """d2V/dx2."""
    s = 1.0 / np.cosh(x / A) ** 2
    return V0 / A**2 * (4.0 * s - 6.0 * s**2)


def exact_orbit(theta):
    return A * np.arcsinh(RHO * np.cos(theta))


def exact_log_kappa():
    return math.log(2.0 * math.sqrt(math.pi * ALPHA / B_RATIO)) + ALPHA * (B_RATIO - 1.0) ** 2 / B_RATIO


def exact_action():
    """Euclidean action measured from the barrier top."""
    return -ALPHA * (B_RATIO - 1.0) ** 2 / B_RATIO


def exact_coefficients(kmax, grid=FINE):
    theta = np.pi * (np.arange(grid) + 0.5) / grid
    x = exact_orbit(theta)
    k = np.arange(kmax)
    basis = np.cos(np.outer(k, theta))
    c = 2.0 / grid * basis @ x
    c[0] *= 0.5
    return c


# --- cosine orbit on the Clenshaw-Curtis grid -------------------------------

def cc_weights(M):
    """Trapezoid weights on theta_j = pi j / M, j = 0..M, for int_0^pi."""
    w = np.full(M + 1, np.pi / M)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def cosine_action(c, M):
    """S - beta V0 for x(theta) = sum_k c_k cos(k theta), quadrature on M + 1 nodes."""
    K = c.size
    k = np.arange(K)
    nu = 2.0 * np.pi * k / BETA
    kinetic = 0.5 * MASS * (BETA / 2.0) * np.sum(nu**2 * c**2)
    theta = np.pi * np.arange(M + 1) / M
    x = np.cos(np.outer(theta, k)) @ c
    pot = (BETA / np.pi) * cc_weights(M) @ (potential(x) - V0)
    return kinetic + pot


def cosine_newton(K, M, c_start):
    """Newton on the K cosines until a full step no longer lowers the residual.

    Returns the iterate with the smallest residual and every residual seen.
    """
    k = np.arange(K)
    nu2 = (2.0 * np.pi * k / BETA) ** 2
    theta = np.pi * np.arange(M + 1) / M
    basis = np.cos(np.outer(theta, k))
    w = (BETA / np.pi) * cc_weights(M)
    c = np.zeros(K)
    n = min(K, c_start.size)
    c[:n] = c_start[:n]
    history = []
    best = None
    while True:
        x = basis @ c
        grad = MASS * (BETA / 2.0) * nu2 * c + basis.T @ (w * force_term(x))
        res = float(np.max(np.abs(grad[1:])))
        history.append(res)
        if best is not None and res >= history[-2]:
            break
        best = c
        jac = MASS * (BETA / 2.0) * np.diag(nu2) + basis.T @ ((w * curvature(x))[:, None] * basis)
        # c_0 is fixed at zero by the reflection x -> -x of the barrier.
        step = np.zeros(K)
        step[1:] = np.linalg.solve(jac[1:, 1:], -grad[1:])
        c = c + step
    return best, history


def projected_residual(c, M=FINE):
    """max_k>=1 |dS/dc_k| with the Galerkin integrals done on a fine grid."""
    K = c.size
    k = np.arange(K)
    nu2 = (2.0 * np.pi * k / BETA) ** 2
    theta = np.pi * np.arange(M + 1) / M
    basis = np.cos(np.outer(theta, k))
    w = (BETA / np.pi) * cc_weights(M)
    grad = MASS * (BETA / 2.0) * nu2 * c + basis.T @ (w * force_term(basis @ c))
    return float(np.max(np.abs(grad[1:])))


# --- Hill determinant -------------------------------------------------------

def curvature_fourier(c, nmax):
    """Fourier coefficients W_n of W(theta) = V''(x(theta)) / m, n = 0..nmax.

    On grid points W_n picks up W_(grid - n), which the decay puts below eps,
    and the grid resolves every n <= nmax.
    """
    grid = nmax + max(nmax + 1, math.ceil(LN_INV_EPS / ETA))
    theta = 2.0 * np.pi * np.arange(grid) / grid
    k = np.arange(c.size)
    x = np.cos(np.outer(theta, k)) @ c
    wt = curvature(x) / MASS
    coef = np.fft.rfft(wt) / grid
    return coef[: nmax + 1].real


def log_free(M):
    j = np.arange(1, M + 1)
    return 2.0 * np.sum(np.log((2.0 * np.pi * j / BETA) ** 2))


def periodic_pair_sum(n, w0):
    """Sum of G_j G_(j-n) over every integer j, G_q = 1 / (nu_q^2 + w0).

    The G_q are the Fourier coefficients of the periodic Green's function
    g(tau) = cosh(w (beta/2 - tau)) / (2 w sinh(w beta/2)), w^2 = w0, so the
    sum is beta times the n-th cosine moment of g^2 over one period.
    For w0 < 0 the same moment holds with w = i W.
    """
    nu2 = (2.0 * np.pi * n / BETA) ** 2
    if w0 > 0.0:
        w = math.sqrt(w0)
        val = 1.0 / (math.tanh(0.5 * w * BETA) * w * (4.0 * w0 + nu2))
        if n == 0:
            val += BETA / (8.0 * w0 * math.sinh(0.5 * w * BETA) ** 2)
    else:
        w = math.sqrt(-w0)
        val = 1.0 / (math.tan(0.5 * w * BETA) * w * (-4.0 * w0 - nu2))
        if n == 0:
            val += BETA / (-8.0 * w0 * math.sin(0.5 * w * BETA) ** 2)
    return BETA * val


def exterior_pair_sum(n, M, w0):
    """Sum of G_j G_(j-n) over pairs with |j| > M or |j - n| > M."""
    j = np.arange(max(-M, n - M), min(M, n + M) + 1, dtype=float)
    g = lambda q: 1.0 / ((2.0 * np.pi * q / BETA) ** 2 + w0)
    return periodic_pair_sum(n, w0) - float(np.sum(g(j) * g(j - n)))


def hill_logdet_ratio(W, M, closure=True, tail="lead"):
    """log |det' L / det' L0| on the window |j| <= M, plus the optional closures.

    tail: "none", "lead" (2/(3M^3)), "two" (2/(3M^3) + (|n|-1)/M^4), or
    "exact" (the second-order exterior pair sum with the diagonal resolvent).
    """
    j = np.arange(-M, M + 1)
    n = j[:, None] - j[None, :]
    L = W[np.abs(n)]
    L = L + np.diag((2.0 * np.pi * j / BETA) ** 2)
    ev = np.linalg.eigvalsh(L)
    zero = int(np.argmin(np.abs(ev)))
    kept = np.delete(ev, zero)
    neg = int(np.sum(kept < 0))
    val = float(np.sum(np.log(np.abs(kept)))) - log_free(M)
    if closure:
        w0 = W[0]
        jj = np.arange(1, M + 1)
        nu2 = (2.0 * np.pi * jj / BETA) ** 2
        inside = 2.0 * np.sum(np.log1p(w0 / nu2))
        half = 0.5 * BETA * math.sqrt(abs(w0))
        full = 2.0 * math.log((math.sinh(half) if w0 > 0 else math.sin(half)) / half)
        val += full - inside
    if tail != "none":
        scale = (BETA / (2.0 * np.pi)) ** 4
        total = 0.0
        for nn in range(1, W.size):
            if tail == "lead":
                pair = scale * 2.0 / (3.0 * M**3)
            elif tail == "two":
                pair = scale * (2.0 / (3.0 * M**3) + (nn - 1.0) / M**4)
            else:
                pair = exterior_pair_sum(nn, M, w0=W[0])
            # +n and -n contribute equally.
            total += 2.0 * W[nn] ** 2 * pair
        val += -0.5 * total
    return val, neg


def log_kappa_cosine(c, M_hill, M_quad, closure=True, tail="lead"):
    K = c.size
    k = np.arange(K)
    nu = 2.0 * np.pi * k / BETA
    b_int = MASS * (BETA / 2.0) * np.sum(nu**2 * c**2)
    s = cosine_action(c, M_quad)
    W = curvature_fourier(c, 2 * M_hill + 2)
    logdet, neg = hill_logdet_ratio(W, M_hill, closure=closure, tail=tail)
    return -0.5 * logdet + 0.5 * math.log(2.0 * math.pi * b_int) - s, neg


# --- bead ladder ------------------------------------------------------------

def bead_log_kappa(N):
    """Ring-polymer factor on N beads, Newton from the closed-form orbit.

    Newton runs until a full step no longer lowers the largest gradient
    component, and the ring with the smallest one is scored.
    """
    bn = BETA / N
    theta = 2.0 * np.pi * np.arange(N) / N
    x = exact_orbit(theta)
    idx = np.arange(N)
    best, best_g = None, None
    while True:
        lap = 2.0 * x - np.roll(x, 1) - np.roll(x, -1)
        grad = MASS / bn**2 * lap + force_term(x)
        gmax = float(np.max(np.abs(grad)))
        if best is not None and gmax >= best_g:
            break
        best, best_g = x, gmax
        H = np.diag(2.0 * MASS / bn**2 + curvature(x))
        H[idx, (idx + 1) % N] -= MASS / bn**2
        H[idx, (idx - 1) % N] -= MASS / bn**2
        # The phase mode makes H singular; lstsq drops it at its default rank cut.
        x = x - np.linalg.lstsq(H, grad, rcond=None)[0]
    x = best
    H = np.diag(2.0 / bn**2 + curvature(x) / MASS)
    idx = np.arange(N)
    H[idx, (idx + 1) % N] -= 1.0 / bn**2
    H[idx, (idx - 1) % N] -= 1.0 / bn**2
    ev = np.linalg.eigvalsh(H)
    zero = int(np.argmin(np.abs(ev)))
    kept = np.delete(ev, zero)
    b_n = MASS * np.sum((np.roll(x, -1) - x) ** 2)
    s_n = bn * np.sum(potential(x) - V0) + b_n / (2.0 * bn)
    logk = (
        math.log(N)
        - (N - 1) * math.log(bn)
        - 0.5 * float(np.sum(np.log(np.abs(kept))))
        + 0.5 * math.log(2.0 * math.pi * N * b_n / BETA)
        - s_n
    )
    return logk, int(np.sum(kept < 0))


def main():
    host = begin()
    code = git_head(Path(__file__).resolve().parent)
    t0 = time.perf_counter()
    exact = exact_log_kappa()
    c_exact = exact_coefficients(K_EXACT)

    # Orbit cutoff: the Hill determinant is held at the largest window of the
    # Hill curve with the exact second-order exterior sum, so the curve
    # isolates the cosine orbit.
    m_ref = max(HILL_SCAN)
    spectral = []
    aliased = []
    c_prev = c_exact
    for K in K_SCAN:
        c, hist = cosine_newton(K, 2 * K, c_start=c_prev)
        c_prev = c
        logk, neg = log_kappa_cosine(c, M_hill=m_ref, tail="exact", M_quad=2 * K)
        spectral.append({
            "K": K, "M_quad": 2 * K, "newton_residuals": hist,
            "projected_residual": projected_residual(c),
            "log_kappa": logk, "abs_error_log_kappa": logk - exact,
            "action_error": cosine_action(c, FINE) - exact_action(),
            "coefficient_error": float(np.max(np.abs(c - c_exact[:K]))),
            "negative_modes": neg,
        })
        ca, hista = cosine_newton(K, K, c_start=c_exact[:K])
        logka, nega = log_kappa_cosine(ca, M_hill=m_ref, tail="exact", M_quad=K)
        aliased.append({
            "K": K, "M_quad": K, "newton_residuals": hista,
            "projected_residual": projected_residual(ca),
            "log_kappa": logka, "abs_error_log_kappa": logka - exact,
            "action_error": cosine_action(ca, FINE) - exact_action(),
            "coefficient_error": float(np.max(np.abs(ca - c_exact[:K]))),
            "negative_modes": nega,
        })

    # Hill cutoff: the orbit is held at K_CONV cosines on M = 2 K_CONV nodes.
    c_conv, _ = cosine_newton(K_CONV, 2 * K_CONV, c_start=c_prev)
    hill = []
    for M in HILL_SCAN:
        rows = {}
        for label, cl, tl in (
            ("truncated", False, "none"),
            ("closure", True, "none"),
            ("closure_lead_tail", True, "lead"),
            ("closure_two_term_tail", True, "two"),
            ("closure_exact_tail", True, "exact"),
        ):
            logk, neg = log_kappa_cosine(c_conv, M_hill=M, closure=cl, tail=tl, M_quad=FINE)
            rows[label] = logk - exact
        rows["negative_modes"] = neg
        hill.append({"M": M, **rows})

    beads = []
    for N in BEAD_SCAN:
        logk, neg = bead_log_kappa(N)
        beads.append({"N": N, "log_kappa": logk, "abs_error_log_kappa": logk - exact, "negative_modes": neg})
    # Even-power extrapolation from the last three rungs, log kappa = L + c2/N^2 + c4/N^4.
    rich = []
    for i in range(2, len(beads)):
        ns = np.array([beads[i - 2]["N"], beads[i - 1]["N"], beads[i]["N"]], dtype=float)
        ys = np.array([beads[i - 2]["log_kappa"], beads[i - 1]["log_kappa"], beads[i]["log_kappa"]])
        A_ = np.vstack([np.ones(3), ns**-2, ns**-4]).T
        L_ = float(np.linalg.solve(A_, ys)[0])
        rich.append({"N": int(ns[-1]), "log_kappa": L_, "abs_error_log_kappa": L_ - exact})

    record = {
        "system": "symmetric Eckart barrier V0 sech^2(x/a)",
        "parameters": {
            "V0": V0, "a": A, "alpha": ALPHA, "beta_over_beta_c": B_RATIO,
            "mass": MASS, "beta": BETA, "omega_b": OMEGA_B, "rho": RHO,
            "eta": ETA, "hbar": 1.0,
        },
        "closed_form": {
            "kappa": math.exp(exact), "log_kappa": exact,
            "action_from_top": exact_action(),
            "b_int": 2.0 * ALPHA * (1.0 - 1.0 / B_RATIO),
            "orbit": "x(theta) = a asinh(rho cos theta)",
            "kappa_formula": "2 sqrt(pi alpha / b) exp(alpha (b-1)^2 / b)",
            "coefficient_decay_rate": ETA,
        },
        "tolerance_log_kappa": TOL,
        "machine_epsilon": EPS,
        "fine_quadrature_nodes": FINE,
        "exact_cosines": K_EXACT,
        "converged_cosines": K_CONV,
        "exact_coefficients": c_exact.tolist(),
        "converged_coefficients": c_conv.tolist(),
        "spectral_dealiased": spectral,
        "spectral_aliased": aliased,
        "hill_reference_cutoff": m_ref,
        "hill_cutoff": hill,
        "beads": beads,
        "beads_extrapolated": rich,
        "seconds": time.perf_counter() - t0,
        "command": " ".join(
            [f"{k}={os.environ[k]}" for k in THREAD_VARS if k in os.environ]
            + ["python3 scripts/worked_eckart.py"]
        ),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "machine": platform.machine(),
        },
        "code": code,
        "host": finish(host),
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(f"closed form kappa {math.exp(exact):.15g}")
    for row, al in zip(spectral, aliased):
        print(
            f"K {row['K']:3d} dlogk {row['abs_error_log_kappa']:+.3e} dS {row['action_error']:+.3e}"
            f" dc {row['coefficient_error']:.2e} r {row['projected_residual']:.1e}"
            f" | aliased dlogk {al['abs_error_log_kappa']:+.3e}"
            f" dS {al['action_error']:+.3e} dc {al['coefficient_error']:.2e}"
            f" r {al['projected_residual']:.1e}"
        )
    for row in hill:
        print(
            f"Hill M {row['M']:3d} trunc {row['truncated']:+.3e} closure {row['closure']:+.3e}"
            f" lead {row['closure_lead_tail']:+.3e} two {row['closure_two_term_tail']:+.3e}"
            f" exact {row['closure_exact_tail']:+.3e} neg {row['negative_modes']}"
        )
    for row in beads:
        print(f"N {row['N']:5d} dlogk {row['abs_error_log_kappa']:+.3e} neg {row['negative_modes']}")
    for row in rich:
        print(f"extrapolated to N {row['N']:5d} dlogk {row['abs_error_log_kappa']:+.3e}")
    print("wrote", OUT, f"{record['seconds']:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
