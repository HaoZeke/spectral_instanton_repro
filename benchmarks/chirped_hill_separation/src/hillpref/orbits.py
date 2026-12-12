"""Exact periodic orbits used as curvature inputs.

Double well
    V(x) = (1/4) (x^2 - 1)^2
    x(τ) = b sn(γ τ, m),   β = 4 sqrt(1+m) K(m)
    b^2 = 2m/(1+m),  γ = 1/sqrt(1+m)

The fluctuation operator -d²/dτ² + V''(x(τ)) is a Lamé operator of order 2.
Its five algebraic eigenvalues are closed form; the negative one is the
separation mode and is exponentially small as β → ∞.

Eckart barrier
    V(x) = V0 sech^2(x)
    sinh x(τ) = A sin(2π τ / β),   E = 2 π² / β²,   A = sqrt(V0/E - 1)
    for β larger than the crossover period 2π/sqrt(2 V0).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipj, ellipk

OMEGA_WELL = np.sqrt(2.0)  # V''(±1) = 2 on the double well


def beta_of_m(m):
    m = float(m)
    return float(4.0 * np.sqrt(1.0 + m) * ellipk(m))


def m_of_beta(beta, n_iter=80):
    """Modulus whose elliptic period equals `beta` (> 2π)."""
    beta = float(beta)
    if beta <= 2.0 * np.pi:
        raise ValueError("beta must exceed the crossover period 2π")
    lo, hi = 0.0, 1.0 - 1e-16
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if beta_of_m(mid) < beta:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lame_eigenvalues(m):
    """Algebraic eigenvalues of -d²/dτ² + 3 b² sn²(γτ) - 1.

    The negative entry is stable for m → 1: the subtraction that produces
    it has been rationalized to -3(1-m)² / [(1+m)(1+m+2s)].
    """
    m = float(m)
    s = np.sqrt(m * m - m + 1.0)
    denom = 1.0 + m
    lam_neg = -3.0 * (1.0 - m) ** 2 / (denom * (denom + 2.0 * s))
    return {
        "translation": 0.0,
        "sn_cn": 3.0 / denom,
        "sn_dn": 3.0 * m / denom,
        "upper": (denom + 2.0 * s) / denom,
        "negative": float(lam_neg),
        "sqrt_discriminant": float(s),
    }


def separation_asymptotic(beta):
    """Leading low-temperature size of the negative/separation eigenvalue.

    λ ~ -96 exp(-ω β / 2), ω = √2, from (1-m) ~ 16 exp(-β/(2√2)) and
    λ ~ -(3/8)(1-m)². The prefactor 96 is asymptotic, not used as a fit.
    """
    omega = OMEGA_WELL
    return float(-96.0 * np.exp(-0.5 * omega * beta))


class DoubleWell:
    """Symmetric double-well periodic instanton at fixed period β."""

    name = "double_well"
    expected_negative = 1

    def __init__(self, beta):
        self.beta = float(beta)
        self.m = m_of_beta(self.beta)
        self.beta = beta_of_m(self.m)  # lock β to the elliptic period
        self.b = float(np.sqrt(2.0 * self.m / (1.0 + self.m)))
        self.gamma = float(1.0 / np.sqrt(1.0 + self.m))
        self.energy = ((1.0 - self.m) / (2.0 * (1.0 + self.m))) ** 2
        self.omega_ref = OMEGA_WELL
        self.omega_ref_sq = 2.0
        self.reference_is_well = True

    def _jacobi(self, tau):
        sn, cn, dn, _ = ellipj(self.gamma * np.asarray(tau, dtype=float), self.m)
        return sn, cn, dn

    def position(self, tau):
        sn, _, _ = self._jacobi(tau)
        return self.b * sn

    def velocity(self, tau):
        _, cn, dn = self._jacobi(tau)
        return self.b * self.gamma * cn * dn

    def curvature(self, tau):
        x = self.position(tau)
        return 3.0 * x * x - 1.0

    def potential(self, x):
        x = np.asarray(x, dtype=float)
        return 0.25 * (x * x - 1.0) ** 2

    def well_curvature(self):
        # V''(x) = 3x² - 1 at the minima x = ±1.
        x_min = 1.0
        return 3.0 * x_min * x_min - 1.0

    def energy_residual(self, n=400):
        tau = np.linspace(0.0, self.beta, n, endpoint=False)
        x = self.position(tau)
        v = self.velocity(tau)
        return float(np.max(np.abs(0.5 * v * v - (self.potential(x) - self.energy))))

    def lame(self):
        return lame_eigenvalues(self.m)


class Eckart:
    """Symmetric Eckart barrier with a closed-form periodic instanton.

    The comparison frequency ω_ref = 1 is a normalization choice. The Eckart
    tails have V'' → 0, so they are not a harmonic well. No rate is formed.
    """

    name = "eckart"
    expected_negative = 1

    def __init__(self, beta, V0=1.0):
        self.beta = float(beta)
        self.V0 = float(V0)
        self.E = 2.0 * np.pi**2 / self.beta**2
        self.beta_crossover = 2.0 * np.pi / np.sqrt(2.0 * self.V0)
        if self.E >= self.V0:
            raise ValueError("beta is not below the Eckart crossover")
        self.A = float(np.sqrt(self.V0 / self.E - 1.0))
        self.omega_theta = 2.0 * np.pi / self.beta
        self.omega_ref = 1.0
        self.omega_ref_sq = 1.0
        self.reference_is_well = False

    def position(self, tau):
        return np.arcsinh(self.A * np.sin(self.omega_theta * np.asarray(tau, dtype=float)))

    def velocity(self, tau):
        theta = self.omega_theta * np.asarray(tau, dtype=float)
        s = self.A * np.sin(theta)
        return self.A * self.omega_theta * np.cos(theta) / np.sqrt(1.0 + s * s)

    def curvature(self, tau):
        x = self.position(tau)
        tanh_x = np.tanh(x)
        sech2 = 1.0 / np.cosh(x) ** 2
        return -2.0 * self.V0 * sech2 * (1.0 - 3.0 * tanh_x * tanh_x)

    def well_curvature(self):
        return self.omega_ref_sq

    def eom_residual(self, n=512):
        """Spectral check of ẍ = V'(x) on the periodic orbit."""
        tau = np.linspace(0.0, self.beta, n, endpoint=False)
        x = np.asarray(self.position(tau), dtype=float)
        # Band-limited derivative via FFT (periodic, smooth).
        freq = np.fft.fftfreq(n, d=self.beta / n) * 2.0 * np.pi
        xdd = np.fft.ifft(-(freq**2) * np.fft.fft(x)).real
        t = np.tanh(x)
        sech2 = 1.0 / np.cosh(x) ** 2
        vprime = -2.0 * self.V0 * sech2 * t
        return float(np.max(np.abs(xdd - vprime)))
