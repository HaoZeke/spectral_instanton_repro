"""One procedure for the cosine instanton at any temperature below the crossover.

The start is the saddle plus one cosine along the unstable mode, at the
amplitude where the action along that cosine is stationary. Newton then runs
on K = 2, 4, 8, ... cosines until two successive actions agree to the action
tolerance. The orbit is the instanton when its projected Jacobian has one
negative eigenvalue. The n-bounce orbits branch off the saddle at
beta = n beta_c, so above 2 beta_c the start can land on one of them instead.
In that case the orbit is solved at beta/2 and followed to beta along the
tangent of its branch, and a beta step whose corrector cannot take the full
Newton step is halved.
"""
import math

import numpy as np

from cc_galerkin import (
    EPS,
    HALVING,
    StepRejected,
    bordered_jacobian,
    dealias_M,
    galerkin_cc,
    newton_cc,
    potential_integral,
    rigid_generators_cc,
)
from hill import _block_logabs_and_inertia, _kernel_shift
from spectral import initial_coefficients, kinetic_integrals


def unstable_curvature(mode, masses, beta, h_ts):
    """Second derivative of the action along x_ts + a u cos(theta) at a = 0."""
    nu1 = 2.0 * math.pi / beta
    return 0.5 * beta * (nu1 ** 2 * float((mode * masses) @ mode) + float(mode @ h_ts @ mode))


def bracket_amplitude(x_ts, mode, masses, beta, h_ts, pes, counter, tol):
    """Amplitude of the single cosine at which the action along it is stationary.

    The search starts where the quadratic action of the cosine equals tol,
    doubles out to the first sign change of dS/da, and bisects until the
    action can change by at most tol across the bracket.
    """
    curv = unstable_curvature(mode, masses, beta, h_ts)
    if curv >= 0.0:
        raise ValueError("beta is not below the crossover; the saddle is the only orbit")
    M = dealias_M(2)

    def slope(amp):
        coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
        residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, M)
        return float(residual[1] @ mode)

    lo = math.sqrt(2.0 * tol / abs(curv))
    f_lo = slope(lo)
    if f_lo >= 0.0:
        raise RuntimeError("the action does not fall along the unstable cosine")
    hi = 2.0 * lo
    f_hi = slope(hi)
    doublings = 1
    while f_hi < 0.0:
        lo, f_lo = hi, f_hi
        hi = 2.0 * lo
        f_hi = slope(hi)
        doublings += 1
    bisections = 0
    while (hi - lo) * max(-f_lo, f_hi) > tol and hi - lo > EPS * hi:
        mid = 0.5 * (lo + hi)
        f_mid = slope(mid)
        bisections += 1
        if f_mid < 0.0:
            lo, f_lo = mid, f_mid
        else:
            hi, f_hi = mid, f_mid
    return 0.5 * (lo + hi), {"curvature": curv, "start": math.sqrt(2.0 * tol / abs(curv)),
                             "doublings": doublings, "bisections": bisections}


# The residual stop bounds the action at second order, but the fluctuation
# determinant is read on the same orbit and moves at first order in the orbit
# error. The accepted orbit is taken on to this fraction of the target, or to
# the residual floor of the surface, before the determinant is read.
DETERMINANT_RESIDUAL_FRACTION = 1e-2


def lift(coeff, K):
    out = np.zeros((K, coeff.shape[1]))
    n = min(K, coeff.shape[0])
    out[:n] = coeff[:n]
    return out


def converge_cosines(coeff, beta, masses, pes, counter, e_ts, tol):
    """Newton on K, 2K, 4K, ... cosines until two successive actions differ by at most tol."""
    stages = []
    prev = None
    K = coeff.shape[0]
    while True:
        try:
            coeff, hist, residual = newton_cc(lift(coeff, K), beta, masses, pes, counter, tol,
                                              dealias_M(K))
        except StepRejected as exc:
            exc.stages = stages
            raise
        kinetic, b_int = kinetic_integrals(coeff, beta, masses)
        action = potential_integral(coeff, beta, pes, counter, e_ts, dealias_M(K)) + kinetic
        stages.append({"cosines": K, "action": action, "b_int": b_int, "residual": residual,
                       "newton": hist})
        if prev is not None and abs(action - prev) <= tol:
            coeff, hist, residual = newton_cc(coeff, beta, masses, pes, counter,
                                              DETERMINANT_RESIDUAL_FRACTION * tol, dealias_M(K),
                                              floor_below=tol)
            stages[-1]["determinant_convergence"] = {"residual": residual, "newton": hist}
            return coeff, stages
        prev = action
        K *= 2


def index_and_tangent(coeff, beta, masses, pes, counter):
    """Negative eigenvalues of the projected Jacobian, and dc/dbeta along the branch.

    At fixed coefficients the spring term of the residual scales as 1/beta
    and the force term as beta.
    """
    K = coeff.shape[0]
    M = dealias_M(K)
    residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, M)
    q = rigid_generators_cc(coeff, beta, masses, M)
    n, nr = jac.shape[0], q.shape[1]
    border = bordered_jacobian(jac, q)
    # Each border constraint adds one negative and one positive eigenvalue.
    _, n_neg = _block_logabs_and_inertia(border, zero=_kernel_shift(border[:n, :n]))
    spring = np.zeros_like(coeff)
    k = np.arange(1, K)
    spring[1:] = masses[None, :] * (2.0 * math.pi * k / beta)[:, None] ** 2 * (beta / 2.0) * coeff[1:]
    d_res = ((residual - 2.0 * spring) / beta).reshape(-1)
    if nr:
        d_res = d_res - q @ (q.T @ d_res)
    tangent = np.linalg.solve(border, np.concatenate([-d_res, np.zeros(nr)]))[:n]
    if nr:
        tangent = tangent - q @ (q.T @ tangent)
    return int(n_neg - nr), tangent.reshape(coeff.shape)


def from_saddle(x_ts, e_ts, h_ts, mode, masses, beta, pes, counter, tol):
    amp, info = bracket_amplitude(x_ts, mode, masses, beta, h_ts, pes, counter, tol)
    info["amplitude"] = amp
    coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
    coeff, stages = converge_cosines(coeff, beta, masses, pes, counter, e_ts, tol)
    return coeff, {"bracket": info, "stages": stages}


def continue_in_beta(coeff, tangent, beta0, beta1, masses, pes, counter, e_ts, tol):
    """Follow the index-one branch from beta0 to beta1.

    Each step aims at beta1. A step is halved when its corrector cannot take
    the full Newton step on the predicted cosine count, when a later solve
    stalls, or when the corrected orbit is not of index one.
    """
    steps = []
    beta = beta0
    step = beta1 - beta0
    while beta < beta1:
        target = beta1 if step >= beta1 - beta else beta + step
        predicted = coeff + (target - beta) * tangent
        try:
            corrected, stages = converge_cosines(predicted, target, masses, pes, counter, e_ts, tol)
            index, new_tangent = index_and_tangent(corrected, target, masses, pes, counter)
        except RuntimeError as exc:
            steps.append({"beta": target, "accepted": False, "reason": str(exc)})
        else:
            if index == 1:
                steps.append({"beta": target, "accepted": True, "index": index, "stages": stages})
                beta, coeff, tangent = target, corrected, new_tangent
                step = beta1 - beta
                continue
            steps.append({"beta": target, "accepted": False, "index": index, "stages": stages})
        step *= HALVING
        if step <= EPS * beta:
            raise RuntimeError(f"continuation stalled at beta {beta:.6e}")
    return coeff, tangent, steps


def find_instanton(x_ts, e_ts, h_ts, mode, masses, beta, pes, counter, tol):
    """Index-one cosine orbit at beta, and its tangent, from the saddle alone."""
    record = {"beta": beta}
    try:
        coeff, start = from_saddle(x_ts, e_ts, h_ts, mode, masses, beta, pes, counter, tol)
        index, tangent = index_and_tangent(coeff, beta, masses, pes, counter)
        start["index"] = index
    except RuntimeError as exc:
        record["from_saddle"] = {"failed": str(exc)}
    else:
        record["from_saddle"] = start
        if index == 1:
            return coeff, tangent, record
    coeff, tangent, record["half_beta"] = find_instanton(
        x_ts, e_ts, h_ts, mode, masses, 0.5 * beta, pes, counter, tol)
    coeff, tangent, record["continuation"] = continue_in_beta(
        coeff, tangent, 0.5 * beta, beta, masses, pes, counter, e_ts, tol)
    return coeff, tangent, record


def fluctuation_nq(k_count):
    """Starting sample count for the fluctuation Hessian.

    The smallest power of two not below 4M: two doublings above the
    dealiased path grid leave room for the Hill window above that grid. The
    window search doubles the count when no window fits.
    """
    need = 4 * dealias_M(k_count)
    nq = 2
    while nq < need:
        nq *= 2
    return nq
