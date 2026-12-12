"""Dealiased half-period Galerkin projection for a cosine instanton.

The orbit is x(theta) = sum_{k=0}^{K-1} c_k cos(k theta), theta = 2 pi tau / beta.
The projected gradient of the action is integrated on Clenshaw-Curtis nodes of
the half-period, theta_j = pi j / M, with M = 2K. A product of two
retained cosines has degree at most 2(K-1) < M, so a quadratic product of
the path does not alias into modes k < K. Endpoint weights are half the
interior weights, which is the discrete cosine orthogonality on this grid.
"""
import math

import numpy as np

EPS = np.finfo(np.float64).eps
# Every search in the solver halves or doubles.
HALVING = 0.5


def cc_grid(M, beta):
    """Return theta, tau, and full-period quadrature weights on the half-period."""
    M = int(M)
    if M < 2:
        raise ValueError("M")
    theta = np.pi * np.arange(M + 1) / M
    tau = beta * theta / (2.0 * math.pi)
    w = np.full(M + 1, beta / M)
    w[0] *= 0.5
    w[-1] *= 0.5
    return theta, tau, w


def dealias_M(k_count):
    """Resolve products of modes k,l < k_count. Their degree is at most 2(k_count-1)."""
    return 2 * int(k_count)


def cosine_at(coeff, theta):
    k = np.arange(coeff.shape[0])
    return np.cos(np.outer(theta, k)) @ coeff


def project_force(samples, theta, weights, k_count):
    """Cosine coefficients of a half-period sample, as a full-period integral.

    samples: (M+1, d). Returns (k_count, d), equal to int_0^beta f cos(k theta) d tau.
    """
    k = np.arange(k_count)
    cos = np.cos(np.outer(theta, k))
    return (weights[:, None] * cos).T @ samples


def galerkin_cc(coeff, beta, masses, pes, counter, want_jacobian, M=None):
    """Residual dS/dc and, optionally, the Jacobian. pes(x, deriv) -> e, g, h."""
    k_count, d = coeff.shape
    if M is None:
        M = dealias_M(k_count)
    theta, tau, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    deriv = 2 if want_jacobian else 1
    e, g, h = pes(x, deriv)
    counter.add(x.shape[0], deriv)
    omega = 2.0 * math.pi / beta
    k = np.arange(k_count)
    force = project_force(g, theta, weights, k_count)
    spring = np.zeros_like(coeff)
    if k_count > 1:
        kk = k[1:]
        spring[1:] = masses[None, :] * (omega * kk)[:, None] ** 2 * (beta / 2.0) * coeff[1:]
    residual = spring + force
    jac = None
    if want_jacobian:
        cos = np.cos(np.outer(theta, k))
        left = weights[:, None] * cos
        mixed = np.einsum("nk,nab,nl->kalb", left, h, cos, optimize=True)
        jac = mixed.reshape(coeff.size, coeff.size)
        for kk_i in range(1, k_count):
            for a in range(d):
                p = kk_i * d + a
                jac[p, p] += masses[a] * (omega * kk_i) ** 2 * (beta / 2.0)
    return residual, jac, e, weights


def potential_integral(coeff, beta, pes, counter, e_ts, M):
    """int (V-Vts) d tau on the half-period grid. Energies only."""
    theta, _, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    energy, _, _ = pes(x, 0)
    counter.add(x.shape[0], 0)
    return float(np.sum(weights * (energy - e_ts)))


def action_from_energies(energy, weights, e_ts, kinetic):
    """Spectral integral of V plus the exact cosine kinetic energy."""
    return float(np.sum(weights * (energy - e_ts)) + kinetic)


def rigid_generators_cc(coeff, beta, masses, M=None):
    """Translations and rotations, projected with the same half-period quadrature."""
    d = coeff.shape[1]
    if d % 3 != 0:
        return np.zeros((coeff.size, 0))
    if M is None:
        M = dealias_M(coeff.shape[0])
    nat = d // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    theta, _, weights = cc_grid(M, beta)
    x = cosine_at(coeff, theta)
    gens = []
    for axis in range(3):
        g = np.zeros_like(coeff)
        g[0, axis::3] = 1.0
        gens.append(g.reshape(-1))
    com = np.average(x.reshape(theta.size, nat, 3), axis=1, weights=m_atom)
    rel = x.reshape(theta.size, nat, 3) - com[:, None, :]
    # Coefficient of a displacement: for k>0, (2/beta) * int f cos; for k=0, (1/beta) * int.
    # project_force returns the integral, so divide by beta/2 or beta.
    for axis in range(3):
        disp = np.cross(np.eye(3)[axis], rel).reshape(theta.size, d)
        integ = project_force(disp, theta, weights, coeff.shape[0])
        integ[0] /= beta
        integ[1:] *= 2.0 / beta
        gens.append(integ.reshape(-1))
    return orthonormal_span(np.column_stack(gens))


def orthonormal_span(a):
    """Orthonormal basis of the columns of a, at the rank of numpy.linalg.matrix_rank.

    That default counts singular values above s_max * max(a.shape) * eps, the
    roundoff bound of the singular value decomposition itself.
    """
    if a.size == 0:
        return np.zeros((a.shape[0], 0))
    u, sv, _ = np.linalg.svd(a, full_matrices=False)
    return u[:, : int(np.sum(sv > sv[0] * max(a.shape) * EPS))]


class StepRejected(RuntimeError):
    """A full Newton step did not lower the residual, or it fell toward the saddle."""


def projected_residual(residual, q, masses):
    """Residual with the rigid motions removed, and its mass-weighted maximum norm."""
    r = residual.reshape(-1)
    if q.shape[1]:
        r = r - q @ (q.T @ r)
    return r, float(np.max(np.abs(r.reshape(residual.shape) / np.sqrt(masses)[None, :])))


def bordered_jacobian(jac, q):
    """Symmetrized Jacobian bordered by the orthonormal rigid generators."""
    n, nr = jac.shape[0], q.shape[1]
    out = np.zeros((n + nr, n + nr))
    out[:n, :n] = 0.5 * (jac + jac.T)
    if nr:
        out[:n, n:] = q
        out[n:, :n] = q.T
    return out


def newton_cc(coeff, beta, masses, pes, counter, tol, M=None, floor_below=None):
    """Bordered Newton on the cosine coefficients until the projected residual is below tol.

    Returns the coefficients, the history of the steps, and the final residual.

    Every step is taken in full. A step is accepted when it lowers the
    residual and keeps at least a quarter of int m xdot^2 d tau, that is,
    half of the amplitude of the orbit; a larger loss is a fall toward the
    saddle. Any other step raises StepRejected: the start lies outside the
    region where Newton converges, and the caller moves the start. The
    Jacobian is built only while the residual is above tol.

    With floor_below set, a step that does not lower a residual already
    below floor_below ends the iteration instead: the residual has reached
    the floor that the gradient and Hessians allow.
    """
    from spectral import kinetic_integrals

    if M is None:
        M = dealias_M(coeff.shape[0])
    hist = []
    residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, M)
    q = rigid_generators_cc(coeff, beta, masses, M)
    r, gmax = projected_residual(residual, q, masses)
    while gmax >= tol:
        _, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, M)
        n, nr = jac.shape[0], q.shape[1]
        step = np.linalg.solve(bordered_jacobian(jac, q), np.concatenate([-r, np.zeros(nr)]))[:n]
        if nr:
            step = step - q @ (q.T @ step)
        correction = 0.5 * abs(float(np.dot(r, step)))
        trial = coeff + step.reshape(coeff.shape)
        r_trial, _, _, _ = galerkin_cc(trial, beta, masses, pes, counter, False, M)
        q_trial = rigid_generators_cc(trial, beta, masses, M)
        r_trial, g_trial = projected_residual(r_trial, q_trial, masses)
        _, b_now = kinetic_integrals(coeff, beta, masses)
        _, b_trial = kinetic_integrals(trial, beta, masses)
        hist.append({"cosines": int(coeff.shape[0]), "quad_M": int(M), "residual": gmax,
                     "action_correction": correction, "step_peak": float(np.max(np.abs(step))),
                     "trial_residual": g_trial, "kinetic_ratio": b_trial / b_now if b_now > 0.0 else None})
        if floor_below is not None and gmax < floor_below and not g_trial < gmax:
            hist[-1]["floor"] = True
            break
        if not (g_trial < gmax and b_trial >= HALVING ** 2 * b_now):
            raise StepRejected(f"full Newton step rejected at residual {gmax:.3e} with "
                               f"{coeff.shape[0]} cosines")
        coeff, r, q, gmax = trial, r_trial, q_trial, g_trial
    return coeff, hist, gmax


def quadrature_self_check(beta=1.0, M=16):
    """int_0^beta cos(k theta) cos(m theta) d tau equals beta/2 (k=m>0) or beta (k=m=0)."""
    theta, _, weights = cc_grid(M, beta)
    worst = 0.0
    # Products with degree <= M-1 are exact; the Nyquist mode is not.
    for k in range(M):
        for m in range(M):
            if k + m > M - 1:
                continue
            f = np.cos(k * theta) * np.cos(m * theta)
            got = float(np.sum(weights * f))
            if k != m:
                exact = 0.0
            elif k == 0:
                exact = beta
            else:
                exact = beta / 2.0
            worst = max(worst, abs(got - exact))
    return worst
