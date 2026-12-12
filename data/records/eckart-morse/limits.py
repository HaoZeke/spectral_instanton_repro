#!/usr/bin/env python3
"""Exact limits of the coupled Eckart--Morse benchmark of J. Chem. Phys. 164,
024104 (2026): the uncoupled rate and the wide-coupling (sigma_e -> inf) shift.

    python3 limits.py > limits.json

Eckart barrier V0 sech^2(x/a), V0 = gamma^2/(2 pi^2 m a^2), gamma = 12,
m = 1836, a = 0.6604, beta = 2 gamma / V0; Morse levels
eps_n(chi) = omega [(n+1/2) - chi (n+1/2)^2], omega = 0.0032,
chi_inf = 0.01, chi_0 = 0.1.

Uncoupled: k = (1/2 pi beta) int P(E) e^{-beta E} dE / Q_trans with the closed
Eckart transmission P, and ln kappa = ln(k / k_TST), k_TST =
e^{-beta V0} / sqrt(2 pi beta m).

Wide coupling: channel n crosses the barrier on a plateau eps_n(chi_0) -
eps_n(chi_inf) < 0 of width ~sigma_e, so P_n(E) = P(E - eps_n(chi_0)) for
E > eps_n(chi_inf), and zero below, where the channel is closed in the
reactant. The ratio of the thermal integrals is the exact shift.
"""
import json
import math

import numpy as np

g, m, a, om, ci, c0 = 12.0, 1836.0, 0.6604, 0.0032, 0.01, 0.1
V0 = g * g / (2 * math.pi**2 * m * a * a)
beta = 2 * g / V0
delta = math.sqrt(2 * m * V0 * a * a - 0.25)
closed = math.cosh(math.pi * delta) ** 2
x, w = np.polynomial.legendre.leggauss(64)


def P(E):
    s = np.sinh(math.pi * np.sqrt(2 * m * E) * a) ** 2
    return s / (s + closed)


def thermal(u0, span=60.0, panels=400):
    """int_{u0}^{u0+span} e^{-u} P(u/beta) du on Gauss-Legendre panels."""
    edges = u0 + np.linspace(0.0, span, panels + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        u = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        total += (0.5 * (hi - lo) * w * np.exp(-u) * P(u / beta)).sum()
    return total


def levels(chi):
    n = np.arange(int(0.5 / chi + 0.5))
    xx = n + 0.5
    xx = xx[xx < 0.5 / chi]
    return om * (xx - chi * xx * xx)


rate = thermal(0.0) / beta / (2 * math.pi * math.sqrt(m / (2 * math.pi * beta)))
tst = math.exp(-beta * V0) / math.sqrt(2 * math.pi * beta * m)
e0, ei = levels(c0), levels(ci)
num = sum(math.exp(-beta * e0[n]) * thermal(beta * max(0.0, ei[n] - e0[n])) for n in range(min(len(e0), len(ei))))
shift = math.log(num / (np.exp(-beta * ei).sum() * thermal(0.0)))
naive = math.log(np.exp(-beta * e0).sum() / np.exp(-beta * ei).sum())
print(json.dumps({
    "beta": beta, "barrier": V0,
    "uncoupled_ln_kappa": math.log(rate / tst),
    "uncoupled_rate": rate,
    "wide_shift": shift,
    "partition_ratio_without_closed_channels": naive,
}, indent=1))
