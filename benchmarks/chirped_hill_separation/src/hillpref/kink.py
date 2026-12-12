"""Infinite-line kink determinant ratio for V = (1/4)(x² - 1)².

The kink x = tanh(τ/√2) has fluctuation operator
-d²/dτ² + 2 - 3 sech²(τ/√2) and vacuum operator -d²/dτ² + 2.
Even and odd Gel'fand-Yaglom problems on [0, T], with the even zero mode
removed by the λ-derivative, have the limits 1/6 and 1/4. Their product
is 1/24 = 1/(12 ω²) with ω² = 2.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

OMEGA = np.sqrt(2.0)


def curvature(tau):
    z = np.asarray(tau, dtype=float) / np.sqrt(2.0)
    return 2.0 - 3.0 / np.cosh(z) ** 2


def _end(big_t, left, lam=0.0):
    def rhs(t, y):
        psi, dpsi, eta, deta = y
        w = float(np.asarray(curvature(t)))
        return [dpsi, (w - lam) * psi, deta, (w - lam) * eta - psi]

    y0 = [1.0, 0.0, 0.0, 0.0] if left == "N" else [0.0, 1.0, 0.0, 0.0]
    sol = solve_ivp(rhs, (0.0, float(big_t)), y0, method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1], int(sol.nfev)


def ratio_at(big_t):
    y_n, n_n = _end(big_t, "N")
    y_d, n_d = _end(big_t, "D")
    even = -float(y_n[2]) / np.cosh(OMEGA * big_t)
    odd = float(y_d[0]) / (np.sinh(OMEGA * big_t) / OMEGA)
    return {
        "T": float(big_t),
        "even_primed": float(even),
        "odd": float(odd),
        "product": float(even * odd),
        "target": 1.0 / 24.0,
        "nfev": int(n_n + n_d),
    }


def convergence(times=(8.0, 12.0, 16.0, 20.0)):
    rows = [ratio_at(t) for t in times]
    return {
        "rows": rows,
        "limit_target": 1.0 / 24.0,
        "omega_sq": 2.0,
        "identity": "1/(12 ω²) = 1/24",
    }
