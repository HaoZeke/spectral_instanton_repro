"""Uniform and chirped nonuniform imaginary-time mappings tau(u)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle import RefusalError, RefusalReason


@dataclass(frozen=True)
class TimeMapping:
    """Smooth diffeomorphism mapping spectral angle u to imaginary time tau.

    For `domain="half_period"` (bounce symmetry H(beta - tau) = H(tau)):
        u in [0, pi]  <->  tau in [0, beta / 2]
        tau(u) = (beta / (2*pi)) * (u + sum_{m=1}^M (alpha_m / m) * sin(m * u))
        J(u)   = dtau/du = (beta / (2*pi)) * (1 + sum_{m=1}^M alpha_m * cos(m * u))

    For `domain="full_periodic"` (general periodic H(tau + beta) = H(tau)):
        u in [0, 2*pi] <-> tau in [0, beta]
        tau(u) = (beta / (2*pi)) * (u + sum_{m=1}^M (alpha_m * sin(m*u) - beta_m * cos(m*u) + beta_m) / m)
        J(u)   = (beta / (2*pi)) * (1 + sum_{m=1}^M (alpha_m * cos(m*u) + beta_m * sin(m*u)))
    """

    beta: float
    domain: str = "half_period"
    cos_coeffs: tuple[float, ...] = ()
    sin_coeffs: tuple[float, ...] = ()
    name: str = "uniform"

    @property
    def u_max(self) -> float:
        return np.pi if self.domain == "half_period" else 2.0 * np.pi

    @property
    def tau_max(self) -> float:
        return 0.5 * self.beta if self.domain == "half_period" else self.beta

    def tau(self, u: np.ndarray | float) -> np.ndarray | float:
        u_arr = np.asarray(u, dtype=np.float64)
        scale = self.beta / (2.0 * np.pi)
        res = u_arr.copy()
        for m_idx, a_m in enumerate(self.cos_coeffs, start=1):
            if a_m != 0.0:
                res = res + (a_m / m_idx) * np.sin(m_idx * u_arr)
        if self.domain == "full_periodic":
            for m_idx, b_m in enumerate(self.sin_coeffs, start=1):
                if b_m != 0.0:
                    res = res + (b_m / m_idx) * (1.0 - np.cos(m_idx * u_arr))
        out = scale * res
        return float(out) if np.ndim(u) == 0 else out

    def jacobian(self, u: np.ndarray | float) -> np.ndarray | float:
        u_arr = np.asarray(u, dtype=np.float64)
        scale = self.beta / (2.0 * np.pi)
        res = np.ones_like(u_arr, dtype=np.float64)
        for m_idx, a_m in enumerate(self.cos_coeffs, start=1):
            if a_m != 0.0:
                res = res + a_m * np.cos(m_idx * u_arr)
        if self.domain == "full_periodic":
            for m_idx, b_m in enumerate(self.sin_coeffs, start=1):
                if b_m != 0.0:
                    res = res + b_m * np.sin(m_idx * u_arr)
        out = scale * res
        return float(out) if np.ndim(u) == 0 else out

    def validate(self, n_check: int = 2049, max_aspect_ratio: float = 1.0e5) -> tuple[float, float]:
        if self.beta <= 0.0 or not np.isfinite(self.beta):
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                f"Reciprocal temperature beta must be positive and finite, got {self.beta}.",
            )
        if self.domain not in ("half_period", "full_periodic"):
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                f"Unsupported time-mapping domain '{self.domain}'.",
            )
        if self.domain == "half_period" and any(b != 0.0 for b in self.sin_coeffs):
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                "Half-period bounce symmetry requires even Jacobian J(u) (sin_coeffs must be empty).",
            )

        grid = np.linspace(0.0, self.u_max, n_check)
        j_vals = np.asarray(self.jacobian(grid), dtype=np.float64)
        j_min = float(np.min(j_vals))
        j_max = float(np.max(j_vals))
        if not np.all(np.isfinite(j_vals)) or j_min <= 0.0:
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                f"Time-mapping Jacobian dtau/du is non-positive (min={j_min:.3e}); mapping is not a diffeomorphism.",
                diagnostics={"j_min": j_min, "j_max": j_max},
            )
        if j_max / j_min > max_aspect_ratio:
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                f"Time-mapping compression ratio {j_max / j_min:.3e} exceeds stability limit {max_aspect_ratio:.3e}.",
                diagnostics={"j_min": j_min, "j_max": j_max},
            )
        return j_min, j_max

    def inverse_tau(self, tau_target: np.ndarray | float, tol: float = 1.0e-14) -> np.ndarray | float:
        """Invert tau(u) = tau_target via safeguarded Newton iteration."""
        targets = np.atleast_1d(np.asarray(tau_target, dtype=np.float64))
        slack = tol * max(1.0, self.tau_max)
        if np.any(targets < -slack) or np.any(targets > self.tau_max + slack):
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                "tau inversion target lies outside the mapping range.",
            )
        u_lo = np.zeros_like(targets)
        u_hi = np.full_like(targets, self.u_max)
        u = np.clip(targets * (self.u_max / self.tau_max), 0.0, self.u_max)

        for _ in range(40):
            f = np.asarray(self.tau(u)) - targets
            if np.max(np.abs(f)) <= tol * max(1.0, self.tau_max):
                break
            u_lo = np.where(f < 0.0, np.maximum(u_lo, u), u_lo)
            u_hi = np.where(f > 0.0, np.minimum(u_hi, u), u_hi)
            df = np.asarray(self.jacobian(u))
            if not np.all(np.isfinite(df)) or np.any(df <= 0.0):
                raise RefusalError(
                    RefusalReason.INVALID_TIME_MAPPING,
                    "Jacobian vanished or went nonpositive during tau inversion.",
                )
            u_new = u - f / df
            outside = (u_new <= u_lo) | (u_new >= u_hi)
            u = np.where(outside, 0.5 * (u_lo + u_hi), u_new)

        f = np.asarray(self.tau(u)) - targets
        if np.max(np.abs(f)) > slack:
            raise RefusalError(
                RefusalReason.INVALID_TIME_MAPPING,
                "tau(u) inversion did not converge within 40 iterations.",
            )
        return float(u[0]) if np.ndim(tau_target) == 0 else u

    @classmethod
    def uniform(cls, beta: float, domain: str = "half_period") -> TimeMapping:
        return cls(beta=float(beta), domain=domain, name="uniform")

    @classmethod
    def chirped_focus(
        cls,
        beta: float,
        focus_tau: tuple[float, ...],
        concentration: float = 8.0,
        sharpness: float = 6.0,
        n_harmonics: int = 24,
        domain: str = "half_period",
        name: str = "chirped",
    ) -> TimeMapping:
        """Construct an exact trigonometric chirp clustering nodes near physical `focus_tau`."""
        if concentration <= 1.0:
            return cls.uniform(beta=beta, domain=domain)

        # Iteratively align u-space density peaks with target physical tau locations so
        # J(u) is smallest (highest spectral density du/dtau) right at tau = focus_tau.
        mapping = cls.uniform(beta=beta, domain=domain)
        n_fft = 512
        for _ in range(6):
            focus_u = [float(mapping.inverse_tau(t)) for t in focus_tau]
            if domain == "half_period":
                # Clenshaw-Curtis / DCT-I grid on [0, pi]
                k_grid = np.arange(n_fft + 1, dtype=np.float64)
                u_grid = np.pi * k_grid / n_fft
                weight = np.ones_like(u_grid)
                for u0 in focus_u:
                    weight += (concentration - 1.0) * (
                        np.exp(sharpness * (np.cos(u_grid - u0) - 1.0))
                        + np.exp(sharpness * (np.cos(u_grid + u0) - 1.0))
                    )
                inv_w = 1.0 / weight
                # Exact cosine expansion on [0, pi]
                weights_cc = np.ones(n_fft + 1)
                weights_cc[0] = 0.5
                weights_cc[-1] = 0.5
                a0 = (2.0 / n_fft) * float(np.sum(weights_cc * inv_w)) * 0.5
                cos_c = []
                for m in range(1, n_harmonics + 1):
                    am = (2.0 / n_fft) * float(np.sum(weights_cc * inv_w * np.cos(m * u_grid)))
                    # Raised-cosine / Fejer-style gentle rolloff preserves strict positivity
                    sigma = np.cos(0.5 * np.pi * m / (n_harmonics + 2)) ** 2
                    cos_c.append(sigma * am / a0)
                mapping = cls(
                    beta=float(beta),
                    domain="half_period",
                    cos_coeffs=tuple(cos_c),
                    name=name,
                )
            else:
                u_grid = (2.0 * np.pi / n_fft) * np.arange(n_fft, dtype=np.float64)
                weight = np.ones_like(u_grid)
                for u0 in focus_u:
                    weight += (concentration - 1.0) * np.exp(sharpness * (np.cos(u_grid - u0) - 1.0))
                inv_w = 1.0 / weight
                fft_vals = np.fft.rfft(inv_w) / n_fft
                a0 = float(np.real(fft_vals[0]))
                cos_c = []
                sin_c = []
                for m in range(1, n_harmonics + 1):
                    sigma = np.cos(0.5 * np.pi * m / (n_harmonics + 2)) ** 2
                    cos_c.append(sigma * 2.0 * float(np.real(fft_vals[m])) / a0)
                    sin_c.append(-sigma * 2.0 * float(np.imag(fft_vals[m])) / a0)
                mapping = cls(
                    beta=float(beta),
                    domain="full_periodic",
                    cos_coeffs=tuple(cos_c),
                    sin_coeffs=tuple(sin_c),
                    name=name,
                )

        mapping.validate()
        return mapping
