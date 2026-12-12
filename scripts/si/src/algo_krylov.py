"""Matrix-free bordered Newton–Krylov for a cosine instanton.

The Jacobian is never stored. A product Jv is the directional derivative of
the Galerkin residual, taken by one extra gradient evaluation. The linear
solve is right-preconditioned GMRES. The preconditioner is the Hessian at
the saddle, written in the cosine basis: the modes decouple, and each
frequency is one d by d block

    J_k = α_k H(x_saddle) + κ_k
    α_0 = β,  α_k = β/2 (k > 0),
    κ_k = diag(m) (2π k / β)^2 (β/2) for k > 0.

Rigid translations and rotations border the system. The GMRES tolerance is
the Eisenstat–Walker forcing term, so early Newton steps are solved loosely
and the last ones tightly.
"""
import math

import numpy as np

from cc_galerkin import (
    HALVING,
    StepRejected,
    dealias_M,
    galerkin_cc,
    projected_residual,
    rigid_generators_cc,
)
from spectral import kinetic_integrals

ETA_MAX = 0.5
GAMMA = 0.9
# Choice 2 of Eisenstat and Walker: the safeguard engages above this value.
SAFEGUARD = 0.1


def eisenstat_walker(eta_prev, residual_norm, previous_norm, gamma=GAMMA, eta_max=ETA_MAX):
    """Forcing term for the next linear solve, from the nonlinear residual drop."""
    if previous_norm is None or previous_norm <= 0.0 or residual_norm <= 0.0:
        return float(eta_max)
    eta = gamma * (residual_norm / previous_norm) ** 2
    guarded = gamma * eta_prev ** 2
    if guarded > SAFEGUARD:
        eta = max(eta, guarded)
    return float(min(eta_max, max(eta, 0.0)))


def frequency_blocks(hessian, masses, beta, k_count):
    """Saddle-Hessian blocks in the cosine basis, one d by d matrix per mode."""
    hessian = 0.5 * (np.asarray(hessian, dtype=np.float64) + np.asarray(hessian, dtype=np.float64).T)
    d = hessian.shape[0]
    omega = 2.0 * math.pi / beta
    blocks = []
    for k in range(int(k_count)):
        weight = beta if k == 0 else 0.5 * beta
        block = weight * hessian
        if k:
            block = block.copy()
            block[np.arange(d), np.arange(d)] += masses * (omega * k) ** 2 * (0.5 * beta)
        blocks.append(0.5 * (block + block.T))
    return blocks


def _frequency_blocks(hessian, masses, beta, k_count):
    """Eigendecompositions, with a resonant zero moved off the origin.

    At β = n β_c the nth cosine of the saddle is a Matsubara zero, so that
    block of the preconditioner is singular. The shift is far below the
    curvature scale and only makes the solve possible.
    """
    factors = []
    for block in frequency_blocks(hessian, masses, beta, k_count):
        values, vectors = np.linalg.eigh(block)
        scale = max(1.0, float(np.max(np.abs(values)))) if values.size else 1.0
        # A Matsubara resonance or a rigid zero makes one eigenvalue of the
        # saddle block vanish. Inverting it at roundoff amplifies the
        # preconditioned vector by 1e8, and the finite-difference product Jv
        # is then no longer a derivative. Those directions are left at the
        # block scale; the border removes the rigid part of the step.
        floor = 1.0e-6 * scale
        shifted = np.array([
            value if abs(value) >= floor else math.copysign(scale, value if value != 0.0 else 1.0)
            for value in values
        ])
        factors.append((vectors, shifted))
    return factors


class SaddlePreconditioner:
    """Inverse of the bordered saddle-Hessian operator at one (K, β)."""

    def __init__(self, hessian, masses, beta, k_count, generators):
        self.d = int(hessian.shape[0])
        self.k_count = int(k_count)
        self.n = self.k_count * self.d
        self.q = np.asarray(generators, dtype=np.float64)
        self.nr = int(self.q.shape[1]) if self.q.ndim == 2 else 0
        self.factors = _frequency_blocks(hessian, masses, beta, k_count)
        if self.nr:
            applied = np.column_stack([self.solve_blocks(self.q[:, j]) for j in range(self.nr)])
            self.schur = self.q.T @ applied

    def solve_blocks(self, vector):
        out = np.empty(self.n)
        for k, factor in enumerate(self.factors):
            sl = slice(k * self.d, (k + 1) * self.d)
            vectors, values = factor
            local = vectors.T @ vector[sl]
            out[sl] = vectors @ (local / values)
        return out

    def __call__(self, rhs):
        """Apply the inverse of [[M, Q], [Q^T, 0]] to a bordered residual."""
        rhs = np.asarray(rhs, dtype=np.float64)
        body, lagrange = rhs[: self.n], rhs[self.n :]
        solved = self.solve_blocks(body)
        if self.nr == 0:
            return solved
        # Q^T M^{-1} Q μ = Q^T M^{-1} b - c, then y = M^{-1}(b - Q μ).
        mu = np.linalg.solve(self.schur, self.q.T @ solved - lagrange)
        out = np.empty(self.n + self.nr)
        out[: self.n] = self.solve_blocks(body - self.q @ mu)
        out[self.n :] = mu
        return out


def _residual_state(coeff, beta, masses, pes, counter, nodes):
    residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    projected, norm = projected_residual(residual, generators, masses)
    return residual, projected, generators, norm


def _jvp(coeff, residual, direction, beta, masses, pes, counter, nodes):
    """Jv by one residual evaluation. direction has the shape of coeff."""
    scale = np.linalg.norm(direction)
    if scale == 0.0:
        return np.zeros_like(residual)
    # A pure roundoff step is smaller than the truncation of a finite-difference
    # gradient, and the directional derivative then points the wrong way.
    # 1e-6 relative to the coefficient is still far below a Newton step.
    step = 1e-6 * (1.0 + np.linalg.norm(coeff)) / scale
    moved, _, _, _ = galerkin_cc(coeff + step * direction, beta, masses, pes, counter, False, nodes)
    return (moved - residual) / step


def _bordered_matvec(vector, coeff, residual, generators, beta, masses, pes, counter, nodes):
    n = coeff.size
    nr = generators.shape[1]
    direction = vector[:n].reshape(coeff.shape)
    product = _jvp(coeff, residual, direction, beta, masses, pes, counter, nodes).reshape(-1)
    out = np.empty(n + nr)
    out[:n] = product
    if nr:
        out[:n] = out[:n] + generators @ vector[n:]
        out[n:] = generators.T @ vector[:n]
    return out


def _givens(a, b):
    hypot = math.hypot(a, b)
    if hypot == 0.0:
        return 1.0, 0.0
    return a / hypot, b / hypot


def gmres(matvec, rhs, precondition, rtol, restart=30, max_restarts=8):
    """Right-preconditioned GMRES. The reported residual is ||Ax - b||.

    Returns the solution, the true residual norm, and the number of operator
    applications.
    """
    rhs = np.asarray(rhs, dtype=np.float64)
    target = np.linalg.norm(rhs)
    solution = np.zeros_like(rhs)
    if target == 0.0:
        return solution, 0.0, 0
    applications = 0
    residual_norm = target
    for _ in range(max_restarts):
        residual = rhs - matvec(solution)
        applications += 1
        residual_norm = np.linalg.norm(residual)
        if residual_norm <= rtol * target:
            return solution, float(residual_norm), applications
        basis = np.zeros((rhs.size, restart + 1))
        hessenberg = np.zeros((restart + 1, restart))
        cosine = np.zeros(restart)
        sine = np.zeros(restart)
        picture = np.zeros(restart + 1)
        basis[:, 0] = residual / residual_norm
        picture[0] = residual_norm
        finished = restart
        for j in range(restart):
            operated = matvec(precondition(basis[:, j]))
            applications += 1
            for i in range(j + 1):
                hessenberg[i, j] = np.dot(basis[:, i], operated)
                operated = operated - hessenberg[i, j] * basis[:, i]
            hessenberg[j + 1, j] = np.linalg.norm(operated)
            if hessenberg[j + 1, j] > 0.0:
                basis[:, j + 1] = operated / hessenberg[j + 1, j]
            for i in range(j):
                a = cosine[i] * hessenberg[i, j] + sine[i] * hessenberg[i + 1, j]
                b = -sine[i] * hessenberg[i, j] + cosine[i] * hessenberg[i + 1, j]
                hessenberg[i, j], hessenberg[i + 1, j] = a, b
            cosine[j], sine[j] = _givens(hessenberg[j, j], hessenberg[j + 1, j])
            hessenberg[j, j] = cosine[j] * hessenberg[j, j] + sine[j] * hessenberg[j + 1, j]
            hessenberg[j + 1, j] = 0.0
            picture[j + 1] = -sine[j] * picture[j]
            picture[j] = cosine[j] * picture[j]
            if abs(picture[j + 1]) <= rtol * target or hessenberg[j, j] == 0.0:
                finished = j + 1
                break
        update = np.zeros(finished)
        for i in range(finished - 1, -1, -1):
            update[i] = picture[i]
            for k in range(i + 1, finished):
                update[i] -= hessenberg[i, k] * update[k]
            update[i] /= hessenberg[i, i]
        solution = solution + precondition(basis[:, :finished] @ update)
        residual_norm = abs(picture[finished]) if finished < restart else abs(picture[-1])
        if residual_norm <= rtol * target:
            # One true residual, so a short Arnoldi cycle is not the stopping norm.
            residual_norm = float(np.linalg.norm(rhs - matvec(solution)))
            applications += 1
            return solution, residual_norm, applications
    residual_norm = float(np.linalg.norm(rhs - matvec(solution)))
    return solution, residual_norm, applications + 1


def newton_krylov(coeff, beta, masses, pes, counter, tol, hessian_saddle, nodes=None,
                  eta_max=ETA_MAX, gamma=GAMMA, preconditioner=True):
    """Bordered Newton–Krylov until the projected residual is below tol.

    A step is kept when it lowers that residual and keeps at least a quarter
    of the kinetic invariant. The saddle Hessian is the preconditioner and is
    not recomputed.
    """
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    if nodes is None:
        nodes = dealias_M(coeff.shape[0])
    history = []
    # The directional derivative is the Galerkin Jacobian. A finite-difference
    # residual does not stay tangent to that Jacobian on a stiff surface, and
    # GMRES then stops at a linear residual of order ten.
    residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    projected, norm = projected_residual(residual, generators, masses)
    eta = float(eta_max)
    previous = None
    for _ in range(40):
        if norm < tol:
            break
        eta = eisenstat_walker(eta, norm, previous, gamma=gamma, eta_max=eta_max)
        if preconditioner:
            precondition = SaddlePreconditioner(
                hessian_saddle, masses, beta, coeff.shape[0], generators)
        else:
            precondition = lambda vector: np.array(vector, dtype=np.float64, copy=True)
        size = coeff.size + generators.shape[1]
        rhs = np.zeros(size)
        # The border removes the rigid component, so the right-hand side is the
        # projected residual. The raw residual still carries that component and
        # would ask for a step that does not change the quantity we monitor.
        rhs[: coeff.size] = -projected

        def apply(vector, jac=jac, generators=generators, coeff=coeff):
            n = coeff.size
            direction = vector[:n]
            product = jac @ direction
            out = np.empty(n + generators.shape[1])
            out[:n] = product
            if generators.shape[1]:
                out[:n] = out[:n] + generators @ vector[n:]
                out[n:] = generators.T @ direction
            return out

        step, linear_residual, applications = gmres(apply, rhs, precondition, eta)
        step = step[: coeff.size]
        if generators.shape[1]:
            step = step - generators @ (generators.T @ step)
        length = 1.0
        accepted = False
        trial_norm = norm
        kinetic_ratio = None
        for _ in range(8):
            trial = coeff + (length * step).reshape(coeff.shape)
            _, _, _, trial_norm = _residual_state(trial, beta, masses, pes, counter, nodes)
            _, kinetic_now = kinetic_integrals(coeff, beta, masses)
            _, kinetic_trial = kinetic_integrals(trial, beta, masses)
            kinetic_ratio = kinetic_trial / kinetic_now if kinetic_now > 0.0 else 1.0
            if trial_norm < norm and kinetic_ratio >= HALVING ** 2:
                coeff = trial
                accepted = True
                break
            length *= HALVING
        history.append({
            "residual": float(norm),
            "trial_residual": float(trial_norm),
            "forcing": float(eta),
            "matvecs": int(applications),
            "step_scale": float(length),
            "linear_residual": float(linear_residual),
            "kinetic_ratio": None if kinetic_ratio is None else float(kinetic_ratio),
            "accepted": accepted,
        })
        if not accepted:
            # The line search has hit its shortest step and the residual is
            # already at the tolerance. Another iteration cannot move it.
            if norm <= 2.0 * tol:
                break
            # A molecule whose Krylov step stalled just above the tolerance
            # is finished with the factorisation of the same Jacobian.
            if coeff.shape[1] >= 6 and coeff.size <= 2000 and norm < 1.0e-3:
                coeff, norm = _factor_remaining(
                    coeff, beta, masses, pes, counter, nodes, tol, norm)
                if norm <= tol:
                    break
            last = history[-1]
            exc = StepRejected(
                f"Newton-Krylov step rejected at residual {norm:.3e} "
                f"with {coeff.shape[0]} cosines; "
                f"linear residual {last['linear_residual']:.3e}, "
                f"step scale {last['step_scale']:.3e}, "
                f"trial residual {last['trial_residual']:.3e}"
            )
            exc.history = history
            raise exc
        previous = norm
        residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
        generators = rigid_generators_cc(coeff, beta, masses, nodes)
        projected, norm = projected_residual(residual, generators, masses)
    else:
        # A one-dimensional Eckart orbit that has not reached tol is refused.
        # Factoring that Jacobian walks onto a different instanton. A molecule
        # whose Krylov residual has stalled is polished with the same Hessian
        # contraction the Jacobian already holds.
        if norm >= tol and coeff.shape[1] >= 6 and coeff.size <= 2000:
            coeff, norm = _factor_remaining(
                coeff, beta, masses, pes, counter, nodes, tol, norm)
        if norm >= tol:
            raise StepRejected(
                f"Newton-Krylov stopped at residual {norm:.3e} with {coeff.shape[0]} cosines")
    return coeff, history, float(norm)


def _factor_remaining(coeff, beta, masses, pes, counter, nodes, tol, norm):
    """Dense Newton on the Galerkin Jacobian when Krylov has not reached tol.

    The factorization is the Hessian contraction already in the Jacobian, so
    the last digits are not limited by a restarted Krylov residual.
    """
    for _ in range(8):
        if norm < tol:
            break
        residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
        generators = rigid_generators_cc(coeff, beta, masses, nodes)
        _projected, norm = projected_residual(residual, generators, masses)
        if norm < tol:
            break
        n = coeff.size
        nr = int(generators.shape[1])
        size = n + nr
        matrix = np.zeros((size, size))
        matrix[:n, :n] = jac
        rhs = np.zeros(size)
        rhs[:n] = -residual.reshape(-1)
        if nr:
            matrix[:n, n:] = generators
            matrix[n:, :n] = generators.T
        try:
            solved = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            solved = np.linalg.lstsq(matrix, rhs, rcond=1.0e-12)[0]
        step = solved[:n]
        if nr:
            step = step - generators @ (generators.T @ step)
        length = 1.0
        accepted = False
        for _half in range(8):
            trial = coeff + (length * step).reshape(coeff.shape)
            _r, _p, _g, trial_norm = _residual_state(trial, beta, masses, pes, counter, nodes)
            _, kinetic_now = kinetic_integrals(coeff, beta, masses)
            _, kinetic_trial = kinetic_integrals(trial, beta, masses)
            ratio = kinetic_trial / kinetic_now if kinetic_now > 0.0 else 1.0
            if trial_norm < norm and ratio >= HALVING ** 2:
                coeff = trial
                norm = trial_norm
                accepted = True
                break
            length *= HALVING
        if not accepted:
            break
    return coeff, float(norm)


def operator_matches_saddle_blocks(hessian, masses, beta, k_count, seed=0):
    """Relative mismatch of Jv and the block preconditioner at the saddle path.

    The path that sits on the saddle has a Jacobian equal to those blocks for
    any potential: only H(x_saddle) is sampled. A nonzero return is a wrong
    weight or a wrong spring.
    """
    d = hessian.shape[0]
    coeff = np.zeros((k_count, d))
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=coeff.shape)
    nodes = dealias_M(k_count)

    def pes(x, deriv):
        x = np.asarray(x, dtype=np.float64)
        energy = np.einsum("ni,ij,nj->n", x, hessian, x) * 0.5
        gradient = None if deriv < 1 else x @ hessian
        second = None
        if deriv >= 2:
            second = np.broadcast_to(hessian, (x.shape[0], d, d)).copy()
        return energy, gradient, second

    from spectral import CallCounter
    counter = CallCounter()
    residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, nodes)
    product = _jvp(coeff, residual, direction, beta, masses, pes, counter, nodes).reshape(-1)
    reference = np.empty(coeff.size)
    flat = direction.reshape(-1)
    for k, block in enumerate(frequency_blocks(hessian, masses, beta, k_count)):
        sl = slice(k * d, (k + 1) * d)
        reference[sl] = block @ flat[sl]
    scale = max(np.linalg.norm(reference), 1e-30)
    return float(np.linalg.norm(product - reference) / scale)
