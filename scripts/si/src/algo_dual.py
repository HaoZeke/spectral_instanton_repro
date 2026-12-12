"""A posteriori error on log κ from the residual and the dual solution.

The orbit is stationary in its current cosine space, so the residual that
measures the missing modes lives one space higher. The dual solution is the
sensitivity of log κ, J^T z = ∂ log κ / ∂c. The estimator is the absolute
value of the residual–dual product. It is the stopping rule for the cosine
count: the sweep does not consult a reference rate.
"""
import math

import numpy as np

from algo_det import log_kappa
from cc_galerkin import bordered_jacobian, dealias_M, galerkin_cc, projected_residual, rigid_generators_cc


def _sensitivity(coeff, beta, masses, pes, counter, e_ts, nq):
    """∂ log κ / ∂c by a forward difference. The base rate uses the same grid."""
    base = log_kappa(coeff, beta, masses, pes, counter, e_ts, nq=nq)["log_kappa"]
    flat = coeff.reshape(-1)
    gradient = np.empty(flat.size)
    step = 1e-5 * (1.0 + np.linalg.norm(coeff))
    for i in range(flat.size):
        flat[i] += step
        moved = log_kappa(coeff, beta, masses, pes, counter, e_ts, nq=nq)["log_kappa"]
        gradient[i] = (moved - base) / step
        flat[i] -= step
    return gradient, base


def adjoint_error(coeff, beta, masses, pes, counter, e_ts, nq=None):
    """|R · z| on a cosine space that contains the first omitted modes.

    Returns the estimate, the log κ it was built from, and the projected
    residual of the richer space.
    """
    k_count, d = coeff.shape
    fine_count = k_count + max(2, k_count // 2)
    fine = np.zeros((fine_count, d))
    fine[:k_count] = coeff
    if nq is None:
        nq = max(48, 2 * dealias_M(k_count))
    nodes = dealias_M(fine_count)
    residual, jacobian, _, _ = galerkin_cc(fine, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(fine, beta, masses, nodes)
    projected, norm = projected_residual(residual, generators, masses)
    gradient, logk = _sensitivity(fine, beta, masses, pes, counter, e_ts, nq)
    if generators.shape[1]:
        gradient = gradient - generators @ (generators.T @ gradient)
    size = fine.size + generators.shape[1]
    rhs = np.zeros(size)
    rhs[: fine.size] = gradient
    dual = np.linalg.solve(bordered_jacobian(jacobian, generators), rhs)[: fine.size]
    if generators.shape[1]:
        dual = dual - generators @ (generators.T @ dual)
    estimate = abs(float(np.dot(projected, dual)))
    return {
        "estimate": estimate,
        "log_kappa": float(logk),
        "residual": float(norm),
        "cosines": int(fine_count),
    }


def coefficient_decay_error(coeff, beta, masses):
    """Action-scale tail from the geometric decay of the last cosine amplitudes.

    The second return value is how many further cosines bring that tail under
    the caller’s tolerance; the caller passes the tolerance into `modes_to_add`.
    """
    amps = np.linalg.norm(coeff, axis=1)
    # Modes past the last excited cosine are unused, not a flat tail. A
    # zero-padded lift would otherwise look non-decaying and race to the cap.
    if np.any(amps > 0.0):
        amps = amps[: int(np.max(np.nonzero(amps)[0])) + 1]
    if amps.size < 4 or np.any(amps[-4:] <= 0.0):
        return math.inf, 1.0
    slope = float(np.median(np.diff(np.log(amps[-4:]))))
    if slope >= -1e-8:
        return math.inf, 1.0
    rho = math.exp(slope)
    series = amps[-1] ** 2 * rho ** 2 / (1.0 - rho ** 2)
    omega2 = (2.0 * math.pi * coeff.shape[0] / beta) ** 2
    error = 0.5 * float(np.mean(masses)) * omega2 * (beta / 2.0) * series
    return float(error), float(rho)


def modes_to_add(error, rho, tolerance, k_count):
    """How many cosines the decay estimate says to append."""
    if not math.isfinite(error) or rho >= 1.0:
        return max(2, k_count // 2)
    if error <= tolerance:
        return 0
    extra = math.log(tolerance / error) / (2.0 * math.log(rho))
    return int(max(2, min(k_count, math.ceil(extra))))
