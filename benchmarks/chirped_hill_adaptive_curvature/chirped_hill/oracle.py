"""Force-only electronic-structure oracle and 4-point finite-difference HVP."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np


class RefusalReason(str, Enum):
    INVALID_TIME_MAPPING = "invalid_time_mapping"
    NONSYMMETRIC_OR_BROKEN_HVP = "nonsymmetric_or_broken_hvp"
    DISCONTINUOUS_CURVATURE_JUMP = "discontinuous_curvature_jump"
    UNRESOLVED_MORSE_INDEX_OR_NEAR_ZERO_MODE = "unresolved_morse_index_or_near_zero_mode"
    INVALID_INSTANTON_MORSE_INDEX = "invalid_instanton_morse_index"
    TOLERANCE_NOT_CERTIFIED_WITHIN_BUDGET = "tolerance_not_certified_within_budget"


class RefusalError(RuntimeError):
    def __init__(self, reason: RefusalReason, message: str, diagnostics: dict | None = None):
        super().__init__(f"[{reason.value}] {message}")
        self.reason = reason
        self.message = message
        self.diagnostics = diagnostics or {}


class EnergyGradientOracle:
    """Wraps a potential supplying only (energy, gradient) and counts every call."""

    def __init__(
        self,
        energy_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        dim: int,
    ):
        self._fn = energy_grad_fn
        self.dim = int(dim)
        self.force_calls = 0

    def reset_counter(self) -> None:
        self.force_calls = 0

    def energy_and_gradient(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (self.dim,):
            raise ValueError(f"Expected geometry shape ({self.dim},), got {q_arr.shape}")
        self.force_calls += 1
        energy, grad = self._fn(q_arr)
        grad_arr = np.asarray(grad, dtype=np.float64)
        if not (np.isfinite(energy) and np.all(np.isfinite(grad_arr))):
            raise RefusalError(
                RefusalReason.NONSYMMETRIC_OR_BROKEN_HVP,
                "Non-finite energy or gradient encountered during finite-difference probing.",
            )
        return float(energy), grad_arr


@dataclass(frozen=True)
class NodalCurvatureSample:
    u: float
    tau: float
    hessian: np.ndarray
    symmetry_defect: float
    fd_error_bound: float


class FiniteDifferenceHVP:
    """4-gradient O(h^4) central stencil for Hessian-vector products from gradients only."""

    def __init__(
        self,
        oracle: EnergyGradientOracle,
        step_size: float = 5.0e-4,
        symmetry_tol: float = 1.0e-5,
        sixth_deriv_bound: float = 1.0e4,
    ):
        self.oracle = oracle
        self.step_size = float(step_size)
        self.symmetry_tol = float(symmetry_tol)
        self.sixth_deriv_bound = float(sixth_deriv_bound)
        self.hvp_calls = 0

    def hvp(self, q: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Four-geometry central Richardson stencil: (-g(+2h)+8g(+h)-8g(-h)+g(-2h))/(12h)."""
        v = np.asarray(direction, dtype=np.float64)
        norm_v = float(np.linalg.norm(v))
        if norm_v == 0.0:
            return np.zeros(self.oracle.dim, dtype=np.float64)
        unit_v = v / norm_v
        h = self.step_size

        _, g_p2 = self.oracle.energy_and_gradient(q + 2.0 * h * unit_v)
        _, g_p1 = self.oracle.energy_and_gradient(q + h * unit_v)
        _, g_m1 = self.oracle.energy_and_gradient(q - h * unit_v)
        _, g_m2 = self.oracle.energy_and_gradient(q - 2.0 * h * unit_v)
        self.hvp_calls += 1

        hv_unit = (-g_p2 + 8.0 * g_p1 - 8.0 * g_m1 + g_m2) / (12.0 * h)
        g_scale = max(float(np.linalg.norm(g)) for g in (g_p2, g_p1, g_m1, g_m2))
        # Stencil l1 coefficient is (1+8+8+1)/12 = 1.5.
        roundoff = 1.5 * float(np.finfo(np.float64).eps) * max(1.0, g_scale) / h
        self._grad_roundoff = max(getattr(self, "_grad_roundoff", 0.0), roundoff)
        return norm_v * hv_unit

    def full_hessian(self, q: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Assemble full d x d Hessian at q using d 4-point HVPs (4*d gradient calls)."""
        d = self.oracle.dim
        raw = np.empty((d, d), dtype=np.float64)
        eye = np.eye(d, dtype=np.float64)
        self._grad_roundoff = 0.0
        for j in range(d):
            raw[:, j] = self.hvp(q, eye[:, j])

        sym_defect = float(np.linalg.norm(raw - raw.T, ord=2))
        if sym_defect > self.symmetry_tol:
            raise RefusalError(
                RefusalReason.NONSYMMETRIC_OR_BROKEN_HVP,
                f"Finite-difference Hessian asymmetry {sym_defect:.3e} exceeds tolerance {self.symmetry_tol:.3e}.",
                diagnostics={"symmetry_defect": sym_defect, "symmetry_tol": self.symmetry_tol},
            )

        hess = 0.5 * (raw + raw.T)
        # Truncation remainder of (-g(2h)+8g(h)-8g(-h)+g(-2h))/(12h) is (h^4 / 30) d^5 g / dq^5
        # plus roundoff amplification ~ (18/12) * eps_mach * ||g|| / h.
        trunc = (self.step_size**4 / 30.0) * self.sixth_deriv_bound * np.sqrt(d)
        roundoff = float(self._grad_roundoff)
        fd_bound = float(max(sym_defect, trunc + roundoff))
        return hess, sym_defect, fd_bound


class NodalCurvatureEvaluator:
    """Caches nodal curvature evaluations along u -> q_inst(tau(u)) to guarantee zero duplicate calls."""

    def __init__(
        self,
        path_fn: Callable[[float], np.ndarray],
        tau_fn: Callable[[float], float],
        fd_hvp: FiniteDifferenceHVP,
        periodic_2pi: bool = False,
        cache_tol: float = 1.0e-13,
    ):
        self.path_fn = path_fn
        self.tau_fn = tau_fn
        self.fd_hvp = fd_hvp
        self.periodic_2pi = bool(periodic_2pi)
        self.cache_tol = float(cache_tol)
        self._cache: dict[int, NodalCurvatureSample] = {}

    def _key(self, u: float) -> int:
        u_canon = float(u)
        if self.periodic_2pi and abs(u_canon - 2.0 * np.pi) <= self.cache_tol:
            u_canon = 0.0
        return int(round(u_canon / self.cache_tol))

    @property
    def num_unique_nodes(self) -> int:
        return len(self._cache)

    def evaluate(self, u: float) -> NodalCurvatureSample:
        key = self._key(u)
        if key in self._cache:
            cached = self._cache[key]
            if abs(u - cached.u) <= self.cache_tol:
                return cached
            return NodalCurvatureSample(
                u=float(u),
                tau=float(self.tau_fn(u)),
                hessian=cached.hessian,
                symmetry_defect=cached.symmetry_defect,
                fd_error_bound=cached.fd_error_bound,
            )

        u_eval = 0.0 if (self.periodic_2pi and abs(u - 2.0 * np.pi) <= self.cache_tol) else float(u)
        tau = float(self.tau_fn(u_eval))
        q = self.path_fn(tau)
        hess, sym_def, fd_bound = self.fd_hvp.full_hessian(q)
        sample = NodalCurvatureSample(
            u=float(u),
            tau=tau,
            hessian=hess,
            symmetry_defect=sym_def,
            fd_error_bound=fd_bound,
        )
        self._cache[key] = sample
        return sample
