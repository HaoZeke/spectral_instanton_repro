"""Coupled-channel thermal reference for V = exp(-x^2) + w0^2 (1 + k exp(-x^2)) y^2 / 2.

Recursive Green function on a uniform x grid in the asymptotic oscillator basis
of the transverse mode, with exact discrete lead self-energies; open and closed
channels are retained. K(tau) = (tau/hbar) Int exp(tau (Vtop - E)/hbar) N(E) dE.
"""
import json
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

W0, KAPPA = 0.9, -0.3


def y2_matrix(n, hbar):
    a = np.diag(np.sqrt(np.arange(1, n + 2)), 1)
    y = (a + a.T) * np.sqrt(hbar / (2 * W0))
    return (y @ y)[:n, :n]


def cumulative(energy, hbar, n, dx, half=6.0):
    grid = np.linspace(-half, half, int(round(2 * half / dx)) + 1)
    dx = grid[1] - grid[0]
    t = hbar * hbar / (2 * dx * dx)
    y2 = y2_matrix(n, hbar)
    eps = hbar * W0 * (np.arange(n) + 0.5)
    total = 0.0
    for parity in (0, 1):
        ix = np.arange(parity, n, 2)
        e_ch = eps[ix]
        z0 = (energy - e_ch) / (2 * t)
        z = np.empty(len(ix), complex)
        op = (z0 > 0) & (z0 < 2)
        z[op] = 1 - z0[op] + 1j * np.sqrt(z0[op] * (2 - z0[op]))
        lo = z0 <= 0
        z[lo] = 1 / (1 - z0[lo] + np.sqrt(z0[lo] * (z0[lo] - 2)))
        hi = z0 >= 2
        z[hi] = 1 / (1 - z0[hi] - np.sqrt(z0[hi] * (z0[hi] - 2)))
        sigma = -t * z
        gamma = -2 * sigma.imag
        if not np.any(gamma > 0):
            continue
        coup = 0.5 * W0 * W0 * KAPPA * y2[np.ix_(ix, ix)]
        eye = np.eye(len(ix))
        base = np.diag(energy - e_ch - 2 * t).astype(complex)
        prev = cross = None
        for j, x in enumerate(grid):
            g = np.exp(-x * x)
            h = base - g * (eye + coup)
            if j == 0:
                h = h - np.diag(sigma)
            else:
                h = h - t * t * prev
            if j == len(grid) - 1:
                h = h - np.diag(sigma)
            prev = np.linalg.inv(h)
            cross = prev.copy() if j == 0 else (-t) * cross @ prev
        total += np.sum(gamma[:, None] * gamma[None, :] * np.abs(cross) ** 2)
    return total


def thermal(tau, hbar, n, dx, panels=48, order=16):
    """K(tau) by Gauss-Legendre panels in E from the lowest threshold."""
    x, w = leggauss(order)
    e_lo = 0.5 * hbar * W0 * 1.0001
    e_hi = 1.0 + 40.0 * hbar / tau
    edges = np.linspace(e_lo, e_hi, panels + 1)
    k = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        for xi, wi in zip(x, w):
            e = 0.5 * (b - a) * xi + 0.5 * (a + b)
            k += 0.5 * (b - a) * wi * np.exp(tau * (1.0 - e) / hbar) * cumulative(e, hbar, n, dx)
    return tau / hbar * k


def main():
    hbar = float(sys.argv[1])
    ratios = [float(r) for r in sys.argv[2].split(",")]
    c = 2 * np.pi / np.sqrt(2.0)
    rows = []
    for r in ratios:
        tau = r * c
        a = thermal(tau, hbar, 10, hbar / 6)
        b = thermal(tau, hbar, 10, hbar / 12)
        rich = (4 * b - a) / 3
        basis = thermal(tau, hbar, 14, hbar / 12)
        quad = thermal(tau, hbar, 14, hbar / 12, panels=96)
        ref = rich + (basis - b)
        rows.append(dict(hbar=hbar, ratio=r, reference=ref, grid=abs(rich / b - 1),
                         basis=abs(basis / b - 1), quadrature=abs(quad / basis - 1)))
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
