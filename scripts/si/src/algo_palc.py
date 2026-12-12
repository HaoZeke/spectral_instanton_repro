"""Pseudo-arclength continuation of a cosine instanton in the period β.

The unknown is the orbit together with β. The tangent comes from one
solve with the bordered Jacobian and the analytic derivative of the
residual with respect to β: the spring term scales as 1/β and the force
term scales as β, and the path geometry does not. The step length follows
the turning of that tangent. The cosine count grows from the decay of the
coefficients, and it stops when the dual residual estimate on log κ is
under the tolerance. One sweep, from just below the crossover down to a
final temperature, returns the whole curve.
"""
import math
import time

import numpy as np

from algo_det import log_kappa
from algo_dual import adjoint_error, coefficient_decay_error, modes_to_add
from algo_index import IndexLost, IndexTracker
from algo_krylov import (
    SaddlePreconditioner,
    _residual_state,
    gmres,
    newton_krylov,
)
from cc_galerkin import (
    HALVING,
    StepRejected,
    cosine_at,
    dealias_M,
    galerkin_cc,
    projected_residual,
    rigid_generators_cc,
)
from spectral import KB_DEFAULT, CallCounter, imaginary_mode, initial_coefficients, kinetic_integrals

PHI_TARGET = 0.2


def crossover_beta(hessian, masses):
    """Period at which the saddle's unstable mode is a Matsubara zero."""
    inv = 1.0 / np.sqrt(masses)
    weighted = inv[:, None] * hessian * inv[None, :]
    curvature = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
    unstable = float(curvature[0])
    if unstable >= 0.0:
        raise ValueError("the saddle Hessian has no unstable mode")
    omega = math.sqrt(-unstable)
    return 2.0 * math.pi / omega, omega


def beta_derivative(coeff, residual, beta, masses):
    """∂R/∂β. Exact for a cosine path: geometry is independent of β."""
    spring = np.zeros_like(coeff)
    modes = np.arange(1, coeff.shape[0])
    if modes.size:
        factor = (2.0 * math.pi * modes / beta) ** 2 * (beta / 2.0)
        spring[1:] = masses[None, :] * factor[:, None] * coeff[1:]
    return (residual - 2.0 * spring) / beta


def _lift(coeff, k_count):
    out = np.zeros((int(k_count), coeff.shape[1]))
    out[: coeff.shape[0]] = coeff
    return out


def _mode_curvature(mode, masses, beta, hessian):
    """λ(β) of one unstable cosine, the curvature `_bracket` expands about."""
    nu = 2.0 * math.pi / beta
    return 0.5 * beta * (
        nu ** 2 * float((mode * masses) @ mode) + float(mode @ hessian @ mode))


def _cubic_root(curvature, g3, g4):
    """Nonzero root of λ A + g₃ A²/2 + g₄ A³/6 = 0 with A > 0.

    A = 0 is the saddle. The quadratic in A is the same expansion with that
    root divided out.
    """
    a2 = g4 / 6.0
    a1 = g3 / 2.0
    a0 = curvature
    roots = []
    if abs(a2) <= 1.0e-14 * max(1.0, abs(a1), abs(a0)):
        if a1 != 0.0:
            roots.append(-a0 / a1)
    else:
        disc = a1 * a1 - 4.0 * a2 * a0
        if disc >= 0.0:
            root = math.sqrt(disc)
            roots.append((-a1 + root) / (2.0 * a2))
            roots.append((-a1 - root) / (2.0 * a2))
    positive = [float(root) for root in roots if root > 0.0 and math.isfinite(root)]
    if not positive:
        return None
    return min(positive)


def _bracket(x_ts, mode, masses, beta, hessian, pes, counter, tol):
    """Amplitude of the unstable cosine from the cubic Landau balance.

    λ(β) is the curvature of that cosine. g₃ and g₄ are the next two
    derivatives of its Galerkin slope, so the root is not the saddle and not
    a step small enough that Newton falls back onto it.
    """
    curvature = _mode_curvature(mode, masses, beta, hessian)
    if curvature >= 0.0:
        raise ValueError("beta is not below the crossover")
    nodes = dealias_M(2)

    def slope(amp):
        coeff = initial_coefficients(x_ts, mode, masses, beta, amp, 2)
        residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, nodes)
        return float(residual[1] @ mode)

    step = math.sqrt(2.0 * tol / abs(curvature))
    samples = []
    for factor in (1.0, 2.0, 3.0):
        amp = factor * step
        samples.append((amp, slope(amp)))
    # slope(A)/A − λ = g₃ A/2 + g₄ A²/6.
    reduced = [(amp, value / amp - curvature) for amp, value in samples]
    amp_u, u = reduced[0]
    _amp_v, v = reduced[1]
    g4 = 3.0 * (v - 2.0 * u) / (amp_u ** 2)
    g3 = 2.0 * u / amp_u - g4 * amp_u / 3.0
    cubic = _cubic_root(curvature, g3, g4)
    if cubic is not None and abs(slope(cubic)) <= 0.25 * abs(curvature * cubic):
        return float(cubic)
    lo = step
    hi = lo
    guard = 0
    while slope(hi) < 0.0:
        lo = hi
        hi *= 2.0
        guard += 1
        if guard > 40:
            raise RuntimeError("the unstable cosine did not turn the action up")
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if slope(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def orbit_rms(coeff, x_ts):
    """Cartesian rms of an orbit measured from the saddle coefficients."""
    shifted = np.array(coeff, dtype=np.float64, copy=True)
    shifted[0] = shifted[0] - np.asarray(x_ts, dtype=np.float64)
    return float(np.sqrt(np.mean(shifted ** 2)))


def assert_instanton_seed(coeff, x_ts, amplitude, index):
    """Reject a converged point that fell back onto the saddle or left index 1."""
    rms = orbit_rms(coeff, x_ts)
    excited = float(np.linalg.norm(coeff[1:])) if coeff.shape[0] > 1 else 0.0
    collapsed = excited < 0.1 * abs(float(amplitude))
    if collapsed or (index is not None and int(index) != 1):
        raise StepRejected(
            f"converged orbit is not an index-1 instanton: rms {rms:.3e} bohr, "
            f"excited amplitude {excited:.3e} against the cubic seed {amplitude:.3e}, "
            f"index {index}. The saddle is not a rate"
        )
    return rms


def analytic_tangent(coeff, beta, masses, pes, counter, hessian, sigma, nodes, rtol=1e-8):
    """Unit tangent (∂c, ∂ log β) from the bordered Jacobian.

    The scale σ is fixed for a sweep so that successive tangents are unit
    vectors in one inner product and the angle between them is meaningful.
    """
    residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    deriv = beta_derivative(coeff, residual, beta, masses)
    precondition = SaddlePreconditioner(hessian, masses, beta, coeff.shape[0], generators)
    rhs = np.zeros(coeff.size + generators.shape[1])
    rhs[: coeff.size] = -deriv.reshape(-1)

    n = coeff.size
    if n + generators.shape[1] <= 2000:
        from cc_galerkin import bordered_jacobian
        matrix = bordered_jacobian(jac, generators)
        try:
            solution = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(matrix, rhs, rcond=1.0e-12)[0]
        applications = 1
    else:
        def apply(vector, jac=jac, generators=generators):
            product = jac @ vector[:n]
            out = np.empty(n + generators.shape[1])
            out[:n] = product
            if generators.shape[1]:
                out[:n] = out[:n] + generators @ vector[n:]
                out[n:] = generators.T @ vector[:n]
            return out

        solution, _, applications = gmres(apply, rhs, precondition, rtol, max_restarts=16)
    dc_dlog = beta * solution[: coeff.size].reshape(coeff.shape)
    speed = math.sqrt(float(np.sum(dc_dlog ** 2)) / sigma ** 2 + 1.0)
    return dc_dlog / speed, 1.0 / speed, applications


def _same_length(left, right):
    """Pad the shorter cosine tangent with zeros so a grown orbit still has an angle."""
    if left.shape[0] == right.shape[0]:
        return left, right
    n = max(left.shape[0], right.shape[0])

    def pad(vector):
        if vector.shape[0] == n:
            return vector
        out = np.zeros((n, vector.shape[1]))
        out[: vector.shape[0]] = vector
        return out

    return pad(left), pad(right)


def _overlap(left_c, left_log, right_c, right_log, sigma):
    left_c, right_c = _same_length(left_c, right_c)
    return float(np.sum(left_c * right_c) / sigma ** 2 + left_log * right_log)


def _orient(t_c, t_log, previous, sigma):
    if previous is None:
        return t_c, t_log
    if _overlap(t_c, t_log, previous[0], previous[1], sigma) < 0.0:
        return -t_c, -t_log
    return t_c, t_log


def _arclength_value(coeff, beta, base_c, base_beta, t_c, t_log, sigma, step):
    return float(
        np.sum(t_c * (coeff - base_c)) / sigma ** 2
        + t_log * math.log(beta / base_beta)
        - step)


class _ArclengthPreconditioner:
    """Inverse of the saddle-Hessian arclength Jacobian."""

    def __init__(self, hessian, masses, beta, generators, deriv, t_c, t_log, sigma):
        self.inner = SaddlePreconditioner(hessian, masses, beta, deriv.shape[0], generators)
        self.beta = beta
        self.t_c = t_c.reshape(-1)
        self.t_log = t_log
        self.sigma = sigma
        rhs = np.zeros(self.inner.n + self.inner.nr)
        rhs[: self.inner.n] = deriv.reshape(-1)
        self.along = self.inner(rhs)

    def __call__(self, rhs):
        n = self.inner.n
        nr = self.inner.nr
        body = self.inner(rhs[: n + nr])
        weight = self.t_log / self.beta
        projected = float(np.dot(self.t_c, body[:n])) / self.sigma ** 2
        along = float(np.dot(self.t_c, self.along[:n])) / self.sigma ** 2
        delta_beta = (rhs[-1] - projected) / (weight - along)
        out = np.empty_like(rhs)
        out[: n + nr] = body - delta_beta * self.along
        out[-1] = delta_beta
        return out


def correct_arclength(base_c, base_beta, t_c, t_log, step, sigma, masses, pes, counter,
                      hessian, tol, eta=1e-4, stats=None):
    """Newton corrector on the residual and the arclength constraint together."""
    coeff = base_c + step * t_c
    beta = base_beta * math.exp(step * t_log)
    nodes = dealias_M(coeff.shape[0])
    iterations = 0
    for _ in range(8):
        iterations += 1
        residual, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
        generators = rigid_generators_cc(coeff, beta, masses, nodes)
        _projected, norm = projected_residual(residual, generators, masses)
        deriv = beta_derivative(coeff, residual, beta, masses)
        constraint = _arclength_value(coeff, beta, base_c, base_beta, t_c, t_log, sigma, step)
        if norm < tol and abs(constraint) < 1e-8:
            if stats is not None:
                stats["iterations"] = int(iterations)
            return coeff, beta, norm
        weight = max(np.linalg.norm(residual), 1e-8)
        precondition = _ArclengthPreconditioner(
            hessian, masses, beta, generators, deriv, t_c, t_log, sigma)
        size = coeff.size + generators.shape[1] + 1
        rhs = np.zeros(size)
        rhs[: coeff.size] = -residual.reshape(-1)
        rhs[-1] = -weight * constraint

        def apply(vector, jac=jac, generators=generators, deriv=deriv, beta=beta):
            n = coeff.size
            nr = generators.shape[1]
            product = jac @ vector[:n]
            out = np.empty(size)
            out[:n] = product + deriv.reshape(-1) * vector[-1]
            if nr:
                out[:n] = out[:n] + generators @ vector[n:n + nr]
                out[n:n + nr] = generators.T @ vector[:n]
            out[-1] = weight * (
                float(np.dot(t_c.reshape(-1), vector[:n])) / sigma ** 2
                + t_log * vector[-1] / beta)
            return out

        # The constraint row was scaled by `weight`; the preconditioner was not.
        # Scale the preconditioned constraint the same way by wrapping it.
        def precondition_scaled(vector, raw=precondition, weight=weight):
            adjusted = vector.copy()
            adjusted[-1] = vector[-1] / weight
            solved = raw(adjusted)
            return solved

        if size <= 2000:
            matrix = np.zeros((size, size))
            n = coeff.size
            nr = generators.shape[1]
            matrix[:n, :n] = jac
            if nr:
                matrix[:n, n:n + nr] = generators
                matrix[n:n + nr, :n] = generators.T
            matrix[:n, -1] = deriv.reshape(-1)
            matrix[-1, :n] = weight * t_c.reshape(-1) / sigma ** 2
            matrix[-1, -1] = weight * t_log / beta
            try:
                solution = np.linalg.solve(matrix, rhs)
            except np.linalg.LinAlgError:
                solution = np.linalg.lstsq(matrix, rhs, rcond=1.0e-12)[0]
        else:
            solution, _, _ = gmres(apply, rhs, precondition_scaled, eta)
        delta_c = solution[: coeff.size]
        delta_beta = float(solution[-1])
        length = 1.0
        accepted = False
        for _half in range(6):
            trial = coeff + (length * delta_c).reshape(coeff.shape)
            trial_beta = beta + length * delta_beta
            if trial_beta <= 0.0:
                length *= HALVING
                continue
            _, _, _, trial_norm = _residual_state(trial, trial_beta, masses, pes, counter, nodes)
            trial_n = _arclength_value(
                trial, trial_beta, base_c, base_beta, t_c, t_log, sigma, step)
            _, kinetic_now = kinetic_integrals(coeff, beta, masses)
            _, kinetic_trial = kinetic_integrals(trial, trial_beta, masses)
            ratio = kinetic_trial / kinetic_now if kinetic_now > 0.0 else 1.0
            merit = math.hypot(trial_norm, abs(trial_n))
            base_merit = math.hypot(norm, abs(constraint))
            # A step that stays under the residual bar is on the branch even
            # when roundoff keeps it from a strict decrease.
            better = merit <= base_merit * (1.0 + 1e-3) or trial_norm <= tol
            if better and ratio >= HALVING ** 2:
                coeff, beta = trial, trial_beta
                accepted = True
                break
            length *= HALVING
        if not accepted:
            raise StepRejected(
                f"arclength corrector rejected at residual {norm:.3e}")
    if stats is not None:
        stats["iterations"] = int(iterations)
    residual, _, _, norm = _residual_state(coeff, beta, masses, pes, counter, nodes)
    return coeff, beta, norm


def _jacobian_index(coeff, beta, masses, pes, counter, tracker):
    """Lowest eigenvalues of the cosine Hessian, guarded by the tracker."""
    nodes = dealias_M(coeff.shape[0])
    _, jacobian, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    symmetric = 0.5 * (jacobian + jacobian.T)
    if tracker is None:
        return None
    return tracker.observe(symmetric, generators)


def refine_cosines(coeff, beta, masses, pes, counter, hessian, e_ts, tol, adjoint_tol, k_max,
                   dual=True, tracker=None, score=True):
    """Newton–Krylov, then more cosines until the error bar is met.

    With `dual`, the bar is the residual–dual estimate of log κ. Without it,
    the bar is the coefficient-decay estimate and log κ is the continuum
    determinant evaluated once. Either way the Morse index is observed when
    a tracker is supplied, and a change of index aborts the step.
    """
    start_count = int(coeff.shape[0])
    previous_ratio = None
    previous_decay = None
    converged = None
    while True:
        nodes = dealias_M(coeff.shape[0])
        try:
            coeff, history, norm = newton_krylov(
                coeff, beta, masses, pes, counter, tol, hessian, nodes)
        except StepRejected:
            if converged is None:
                raise
            # More cosines left the Newton basin. The orbit already under the
            # residual bar is the one the march continues.
            kept, info = converged
            info = dict(info)
            info["at_cap"] = True
            return kept, info
        try:
            index_row = _jacobian_index(coeff, beta, masses, pes, counter, tracker)
        except IndexLost as exc:
            exc.orbit = np.array(coeff, copy=True)
            exc.beta = float(beta)
            raise
        iterations = len(history)
        if dual:
            dual_row = adjoint_error(coeff, beta, masses, pes, counter, e_ts)
            estimate = dual_row["estimate"]
            done = estimate <= adjoint_tol or coeff.shape[0] >= k_max
            logk = float(dual_row["log_kappa"])
            adjoint = float(estimate)
        else:
            decay_now, _rho = coefficient_decay_error(coeff, beta, masses)
            estimate = decay_now
            amps = np.linalg.norm(coeff, axis=1)
            # The action weight of a tail falls as 1/β, so a cold orbit can
            # report a tiny action error while the last cosine is still a
            # sizable fraction of the orbit. Comparing the last two modes
            # is not the test: once they are both roundoff their ratio is noise.
            excited = amps[1:]
            peak = float(np.max(excited)) if excited.size else 0.0
            local_ratio = float(amps[-1] / peak) if peak > 0.0 else 0.0
            # In two coordinates the action weight of a tail falls as 1/β and
            # hides a fat cosine. More coordinates make that chase fill the
            # Newton, so the action error stays the stop.
            if coeff.shape[1] == 2:
                decaying = local_ratio <= 1.0e-3
            else:
                decaying = True
            stalled_tail = (
                not decaying
                and coeff.shape[0] > start_count
                and previous_ratio is not None
                and local_ratio >= 0.98 * previous_ratio
                and math.isfinite(decay_now)
                and decay_now <= adjoint_tol
            )
            previous_ratio = local_ratio
            no_progress = (
                previous_decay is not None
                and math.isfinite(decay_now)
                and math.isfinite(previous_decay)
                and decay_now >= 0.98 * max(previous_decay, 1.0e-30)
                and coeff.shape[0] > start_count
                and not (coeff.shape[1] == 2 and not decaying)
            )
            previous_decay = decay_now
            # One refine grows a little. The temperature march carries the
            # count the rest of the way, so the warm start does not fill the cap.
            stepped = (
                coeff.shape[0] >= start_count + 8
                and math.isfinite(decay_now)
                and decay_now <= adjoint_tol
            )
            # A non-finite tail means the coefficients are not yet decaying, so
            # the count still has to grow. The cap is the only other stop.
            # A ratio that does not fall is not cured by filling the cap.
            done = coeff.shape[0] >= k_max or stalled_tail or stepped or no_progress or (
                decaying and math.isfinite(decay_now) and decay_now <= adjoint_tol)
            adjoint = None
            logk = None
        if done:
            decay, _rho = coefficient_decay_error(coeff, beta, masses)
            if logk is None and score:
                logk = float(log_kappa(
                    coeff, beta, masses, pes, counter, e_ts)["log_kappa"])
            return coeff, {
                "residual": float(norm),
                "adjoint": adjoint,
                "log_kappa": logk,
                "decay": float(decay),
                "cosines": int(coeff.shape[0]),
                "at_cap": bool(coeff.shape[0] >= k_max and (
                    estimate is None or not (
                        math.isfinite(estimate) and estimate <= adjoint_tol))),
                "newton": history,
                "newton_iterations": int(iterations),
                "index": None if index_row is None else index_row,
            }
        converged = (np.array(coeff, copy=True), {
            "residual": float(norm),
            "adjoint": adjoint,
            "log_kappa": logk,
            "decay": float(decay_now) if not dual else float(estimate),
            "cosines": int(coeff.shape[0]),
            "at_cap": False,
            "newton": history,
            "newton_iterations": int(iterations),
            "index": None if index_row is None else index_row,
        })
        decay, rho = coefficient_decay_error(coeff, beta, masses)
        extra = modes_to_add(decay, rho, adjoint_tol, coeff.shape[0])
        if extra <= 0:
            extra = 2
        # A single jump to the cap is what stalls the warm Newton. The march
        # adds a few cosines at each accepted temperature.
        extra = min(int(extra), 4)
        coeff = _lift(coeff, min(k_max, coeff.shape[0] + extra))


def solve_from_saddle(x_ts, e_ts, hessian, masses, beta, pes, counter, tol, adjoint_tol, k_max,
                      dual=True, tracker=None, score=True):
    mode, _ = imaginary_mode(hessian, masses)
    amp = _bracket(x_ts, mode, masses, beta, hessian, pes, counter, tol)
    # The cubic root can sit past the convex neighbourhood when the barrier is
    # flat. A shorter piece of the same mode is still the unstable cosine, and
    # Newton grows it to the orbit. The full amplitude is tried first.
    last = None
    for factor in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02):
        seeded = amp * factor
        coeff = initial_coefficients(x_ts, mode, masses, beta, seeded, 4)
        try:
            coeff, info = refine_cosines(
                coeff, beta, masses, pes, counter, hessian, e_ts, tol, adjoint_tol, k_max,
                dual=dual, tracker=tracker, score=score)
            found = None if not info.get("index") else info["index"].get("index")
            assert_instanton_seed(coeff, x_ts, seeded, found)
        except (StepRejected, RuntimeError) as exc:
            last = exc
            continue
        info["amplitude"] = float(seeded)
        return coeff, info
    raise last


def _reactant_frequency(minimum, masses):
    if minimum is None:
        return None
    inv = 1.0 / np.sqrt(masses)
    hessian = np.asarray(minimum["hessian"], dtype=np.float64)
    weighted = inv[:, None] * hessian * inv[None, :]
    positive = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
    positive = positive[positive > 0.0]
    if positive.size == 0:
        return None
    return float(np.sqrt(positive.min()))


def _record(coeff, beta, info, gradients, saddle, minimum, masses):
    temperature = 1.0 / (KB_DEFAULT * beta)
    row = {
        "temperature_K": float(temperature),
        "beta": float(beta),
        "cosines": int(coeff.shape[0]),
        "residual": info["residual"],
        "adjoint": info["adjoint"],
        "log_kappa": info["log_kappa"],
        "decay": info["decay"],
        "at_cap": info["at_cap"],
        "gradients": int(gradients),
        "newton_iterations": int(info.get("newton_iterations") or 0),
    }
    if info.get("index"):
        row["index"] = int(info["index"]["index"])
        row["lowest"] = info["index"]["lowest"]
    omega = _reactant_frequency(minimum, masses)
    if omega is not None and minimum is not None and info["log_kappa"] is not None:
        barrier = float(saddle["energy"]) - float(minimum["energy"])
        # κ times the one-dimensional harmonic TST rate, with the well frequency.
        row["log_k"] = float(info["log_kappa"] + math.log(omega / (2.0 * math.pi)) - beta * barrier)
    return row


def _geometric_bend(coeff):
    """Constant cosine that bends a collinear triatomic, orthogonal to the axis.

    The ends move opposite the middle atom so the centre of mass is unchanged.
    """
    d = coeff.shape[1]
    if d % 3 != 0 or d // 3 != 3:
        return None
    xyz = coeff[0].reshape(3, 3)
    axis = xyz[2] - xyz[0]
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        return None
    axis = axis / norm
    perp = np.array([0.0, 1.0, 0.0])
    perp = perp - axis * float(np.dot(axis, perp))
    if float(np.linalg.norm(perp)) < 1.0e-8:
        perp = np.array([0.0, 0.0, 1.0])
        perp = perp - axis * float(np.dot(axis, perp))
    perp = perp / float(np.linalg.norm(perp))
    disp = np.zeros(d)
    disp[0:3] = -0.5 * perp
    disp[3:6] = perp
    disp[6:9] = -0.5 * perp
    direction = np.zeros(coeff.size)
    direction[:d] = disp
    return direction


def _turning_angle(coeff):
    """Smallest bond angle on a triatomic orbit. π is collinear."""
    if coeff.shape[1] != 9:
        return None
    theta = np.linspace(0.0, math.pi, 48)
    path = cosine_at(coeff, theta)
    angles = []
    for row in path:
        a, b, c = row.reshape(3, 3)
        left, right = a - b, c - b
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom == 0.0:
            continue
        cosine = float(np.clip(np.dot(left, right) / denom, -1.0, 1.0))
        angles.append(math.acos(cosine))
    if not angles:
        return None
    return float(min(angles))


def _release_temperature(coeff, beta, direction, sigma, masses, pes, counter, tol,
                         guess=None, guess_beta=None):
    """Hold the bend amplitude fixed and let the period find the bent sheet.

    Fixed-temperature Newton falls back onto the collinear orbit. The bend
    coordinate is a constraint and β is the free unknown, which is one step of
    pseudo-arclength through the pitchfork. `guess` is the previous amplitude's
    orbit, so the branch is followed rather than jumped.
    """
    nodes = dealias_M(coeff.shape[0])
    origin = np.array(coeff, dtype=np.float64, copy=True)
    if guess is None:
        trial = origin + (float(sigma) * direction).reshape(origin.shape)
        beta_now = float(beta)
    else:
        trial = np.array(guess, dtype=np.float64, copy=True)
        beta_now = float(guess_beta)
    flat = np.asarray(direction, dtype=np.float64).reshape(-1)
    for _ in range(10):
        residual, jac, _, _ = galerkin_cc(trial, beta_now, masses, pes, counter, True, nodes)
        generators = rigid_generators_cc(trial, beta_now, masses, nodes)
        _projected, norm = projected_residual(residual, generators, masses)
        gap = float(np.dot(flat, trial.reshape(-1) - origin.reshape(-1))) - float(sigma)
        if norm < tol and abs(gap) < 1.0e-6:
            return trial, beta_now, float(norm)
        deriv = beta_derivative(trial, residual, beta_now, masses).reshape(-1)
        n = trial.size
        nr = int(generators.shape[1])
        size = n + nr + 1
        matrix = np.zeros((size, size))
        matrix[:n, :n] = jac
        if nr:
            matrix[:n, n:n + nr] = generators
            matrix[n:n + nr, :n] = generators.T
        matrix[:n, -1] = deriv
        matrix[-1, :n] = flat
        rhs = np.zeros(size)
        rhs[:n] = -residual.reshape(-1)
        rhs[-1] = -gap
        step, *_ = np.linalg.lstsq(matrix, rhs, rcond=1.0e-10)
        length = 1.0
        moved = False
        merit = math.hypot(norm, gap)
        for _half in range(6):
            nxt = trial + (length * step[:n]).reshape(trial.shape)
            nxt_beta = beta_now + length * float(step[-1])
            if nxt_beta <= 0.0:
                length *= HALVING
                continue
            _r, _j, _g, trial_norm = _residual_state(
                nxt, nxt_beta, masses, pes, counter, nodes)
            trial_gap = float(np.dot(flat, nxt.reshape(-1) - origin.reshape(-1))) - float(sigma)
            if math.hypot(trial_norm, trial_gap) <= merit * (1.0 + 1.0e-3):
                trial, beta_now = nxt, nxt_beta
                moved = True
                break
            length *= HALVING
        if not moved:
            return None
    _r, _j, _g, norm = _residual_state(trial, beta_now, masses, pes, counter, nodes)
    if norm < 1.0e-4:
        return trial, beta_now, float(norm)
    return None


def _diagram_text(diagram, beta):
    """One line of the pitchfork diagram: amplitude, temperature, index, angle."""
    marked = next((point.get("bifurcation_K") for point in diagram if point.get("bifurcation_K")), None)
    here = float(marked) if marked is not None else 1.0 / (KB_DEFAULT * beta)
    parts = [f"collinear {here:.2f} K"]
    for point in diagram:
        if not point.get("converged"):
            parts.append(f"A={point['amplitude']:.2f} refused")
            continue
        angle = point.get("angle")
        angle_text = "n/a" if angle is None else f"{angle:.3f}"
        parts.append(
            f"A={point['amplitude']:.2f} T={point['temperature_K']:.2f} K "
            f"index {point['index']} angle {angle_text}"
        )
    warm = any(
        point.get("index") == 1 and point.get("temperature_K", 0.0) > here + 0.2
        for point in diagram
    )
    parts.append("subcritical" if warm else "supercritical")
    return "; ".join(parts)


def _follow_bend(coeff, beta, masses, pes, counter, hessian, e_ts, tol, adjoint_tol, k_max):
    """Leave the collinear sheet by pseudo-arclength in the bend and the period.

    A symmetry-breaking step along the bend eigenvector is held fixed while the
    temperature moves. That is the bent branch through the pitchfork. Fixed-
    temperature Newton stays at index 2, so it is not used.
    """
    nodes = dealias_M(coeff.shape[0])
    _, jacobian, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    matrix = 0.5 * (jacobian + jacobian.T)
    if generators.shape[1]:
        projector = np.eye(matrix.shape[0]) - generators @ generators.T
        matrix = projector @ matrix @ projector
    values, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
    order = np.argsort(values)
    scale = float(np.linalg.norm(matrix, ord=np.inf))
    zero = 1.0e-8 * max(1.0, scale)
    # Kernel zeros sit between the instanton and the bend. The bend is the
    # next negative eigenvalue outside that floor: the one that crossed zero.
    negatives = [int(i) for i in order if values[i] < -zero]
    if len(negatives) < 2:
        return None
    direction = vectors[:, negatives[1]]
    scale = float(np.linalg.norm(direction))
    if scale == 0.0:
        return None
    direction = direction / scale
    # Amplitudes past the local root. Each one is a constrained arclength step:
    # the bend coordinate stays at that value and the period is free.
    diagram = []
    best = None
    here = 1.0 / (KB_DEFAULT * beta)
    guess = None
    guess_beta = None
    for sigma in (0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6):
        if guess is not None and guess.shape[0] < 64 and sigma >= 0.4:
            guess = _lift(guess, 64)
            direction = np.concatenate([
                direction.reshape(coeff.shape),
                np.zeros((64 - coeff.shape[0], coeff.shape[1])),
            ]).reshape(-1)
            coeff = _lift(coeff, 64)
        released = _release_temperature(
            coeff, beta, direction.reshape(-1) if np.ndim(direction) else direction,
            sigma, masses, pes, counter, tol,
            guess=guess, guess_beta=guess_beta)
        if released is None:
            diagram.append({
                "amplitude": float(sigma), "converged": False, "bifurcation_K": here,
            })
            continue
        trial, beta_new, norm = released
        try:
            row = _jacobian_index(
                trial, beta_new, masses, pes, counter, IndexTracker(expected=1))
            index = int(row["index"])
            lowest = row["lowest"]
        except IndexLost as exc:
            index = int(exc.found)
            lowest = list(exc.lowest)
        angle = _turning_angle(trial)
        point = {
            "amplitude": float(sigma),
            "converged": True,
            "temperature_K": 1.0 / (KB_DEFAULT * beta_new),
            "index": index,
            "angle": angle,
            "residual": float(norm),
            "lowest": lowest,
            "bifurcation_K": here,
        }
        diagram.append(point)
        guess, guess_beta = trial, beta_new
        transverse = float(np.max(np.abs(trial[:, 1::3]))) if trial.shape[1] >= 3 else 0.0
        if index == 1 and transverse > 1.0e-3 and (best is None or sigma > best[0]):
            best = (sigma, trial, beta_new, norm, row)
    _follow_bend.last_diagram = diagram
    warm = [
        point for point in diagram
        if point.get("index") == 1 and point["temperature_K"] > here + 0.2
    ]
    side = "subcritical" if warm else "supercritical"
    if best is None:
        return None
    _sigma, trial, beta_new, norm, row = best
    info = {
        "residual": float(norm),
        "adjoint": None,
        "log_kappa": None,
        "decay": None,
        "at_cap": False,
        "newton_iterations": 0,
        "index": {"index": 1, "lowest": row["lowest"]},
        "branch_symmetry": 2,
        "branch_diagram": diagram,
        "branch_side": side,
        "beta": float(beta_new),
        "bend_amplitude": float(_sigma),
    }
    return trial, info


def sweep_curve(pes, saddle, minima, masses, t_final=5.0, delta=0.08, tol=1e-6,
                adjoint_tol=1e-3, k_max=24, phi_target=PHI_TARGET, dual=True,
                max_steps=80, score=True):
    """One pseudo-arclength run from just below the crossover down to t_final.

    `saddle` and each entry of `minima` provide x, energy and the Hessian.
    The potential is called as pes(x, deriv). The returned curve is the
    tunneling factor against temperature; `k_tst` multiplies it when a
    minimum has a positive frequency.
    """
    minimum = minima[0] if minima else None
    x_ts = np.asarray(saddle["x"], dtype=np.float64)
    e_ts = float(saddle["energy"])
    hessian = np.asarray(saddle["hessian"], dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    beta_c, omega = crossover_beta(hessian, masses)
    beta = beta_c * (1.0 + delta)
    beta_final = 1.0 / (KB_DEFAULT * t_final)
    if beta >= beta_final:
        raise ValueError("the final temperature is not below the crossover")
    counter = CallCounter()
    tracker = IndexTracker(expected=1)
    started = time.perf_counter()
    coeff, info = solve_from_saddle(
        x_ts, e_ts, hessian, masses, beta, pes, counter, tol, adjoint_tol, k_max,
        dual=dual, tracker=tracker, score=score)
    sigma = max(float(np.linalg.norm(coeff[1:])), 1e-8)
    nodes = dealias_M(coeff.shape[0])
    t_c, t_log, _ = analytic_tangent(coeff, beta, masses, pes, counter, hessian, sigma, nodes)
    if t_log < 0.0:
        t_c, t_log = -t_c, -t_log
    curve = [_record(coeff, beta, info, counter.gradient, saddle, minimum, masses)]
    orbits = [coeff.copy()]
    steps = []
    step = 0.12
    lost = None
    branch_symmetry = 1
    for _ in range(int(max_steps)):
        if beta >= beta_final * (1.0 - 1e-9):
            break
        if t_log > 0.0:
            room = math.log(beta_final / beta) / t_log
            step = min(step, max(room, 1e-4))
        accepted = False
        attempt = step
        followed_here = False
        for _halve in range(8):
            try:
                corrector = {}
                corrected, beta_new, norm = correct_arclength(
                    coeff, beta, t_c, t_log, attempt, sigma, masses, pes, counter,
                    hessian, tol, stats=corrector)
                corrected, info = refine_cosines(
                    corrected, beta_new, masses, pes, counter, hessian, e_ts,
                    tol, adjoint_tol, k_max, dual=dual, tracker=tracker, score=score)
                info["corrector_iterations"] = int(corrector.get("iterations") or 0)
            except (StepRejected, RuntimeError) as exc:
                if isinstance(exc, IndexLost):
                    lost = exc
                    followed = None
                    if exc.found > 1:
                        bent_orbit = getattr(exc, "orbit", None)
                        bent_beta = float(getattr(exc, "beta", beta))
                        followed = _follow_bend(
                            bent_orbit if bent_orbit is not None else coeff,
                            bent_beta, masses, pes, counter, hessian, e_ts,
                            tol, adjoint_tol, k_max)
                    if followed is None or followed_here:
                        reason = str(exc)
                        diagram = getattr(_follow_bend, "last_diagram", None)
                        if exc.found > 1:
                            reason = (
                                f"collinear orbit has index {exc.found} from the bend pairs "
                                f"{exc.lowest}; no bent index-1 branch"
                            )
                            if diagram:
                                reason = reason + " " + _diagram_text(diagram, beta)
                        steps.append({"step": attempt, "accepted": False, "reason": reason})
                        # More cosines do not restore an index. Refuse this step.
                        break
                    corrected, info = followed
                    followed_here = True
                    branch_symmetry = 2
                    beta = float(info.get("beta", bent_beta))
                    steps.append({
                        "step": attempt,
                        "accepted": False,
                        "reason": "bent index-1 branch " + info.get("branch_side", ""),
                        "diagram": info.get("branch_diagram"),
                        "grew": True,
                    })
                    nodes = dealias_M(corrected.shape[0])
                    t_c, t_log, _ = analytic_tangent(
                        corrected, beta, masses, pes, counter, hessian, sigma, nodes)
                    if t_log < 0.0:
                        t_c, t_log = -t_c, -t_log
                    coeff = corrected
                    continue
                steps.append({"step": attempt, "accepted": False, "reason": str(exc)})
                # A rejected step at the cosine cap is a real stall. Below the
                # cap the tail is the usual cause, so grow and retry this step.
                if coeff.shape[0] < k_max and "grew" not in steps[-1]:
                    grown = _lift(coeff, min(k_max, coeff.shape[0] + max(4, coeff.shape[0] // 2)))
                    try:
                        coeff, info = refine_cosines(
                            grown, beta, masses, pes, counter, hessian, e_ts,
                            tol, adjoint_tol, k_max, dual=dual, tracker=tracker, score=score)
                    except (StepRejected, RuntimeError) as grow_exc:
                        steps.append({"step": attempt, "accepted": False, "reason": str(grow_exc), "grew": True})
                    else:
                        steps.append({"step": attempt, "accepted": False, "reason": "grew", "grew": True,
                                      "cosines": int(coeff.shape[0])})
                        nodes = dealias_M(coeff.shape[0])
                        t_c, t_log, _ = analytic_tangent(
                            coeff, beta, masses, pes, counter, hessian, sigma, nodes)
                        continue
                attempt *= HALVING
                continue
            nodes = dealias_M(corrected.shape[0])
            new_c, new_log, _ = analytic_tangent(
                corrected, beta_new, masses, pes, counter, hessian, sigma, nodes)
            new_c, new_log = _orient(new_c, new_log, (t_c, t_log), sigma)
            if new_log < 0.0:
                new_c, new_log = -new_c, -new_log
            if beta_new < beta * (1.0 - 1.0e-8):
                steps.append({
                    "step": attempt, "accepted": False,
                    "reason": f"step increased the temperature to {1.0 / (KB_DEFAULT * beta_new):.3f} K",
                })
                attempt *= HALVING
                continue
            moved = abs(math.log(beta_new / beta))
            near_target = abs(math.log(beta_final / max(beta, 1e-30))) < 1.0e-3
            if moved < 1.0e-4 and not near_target:
                steps.append({
                    "step": attempt, "accepted": False,
                    "reason": (
                        f"arclength step collapsed at {1.0 / (KB_DEFAULT * beta_new):.3f} K "
                        f"with {corrected.shape[0]} cosines"
                    ),
                })
                break
            angle = math.acos(float(np.clip(_overlap(new_c, new_log, t_c, t_log, sigma), -1.0, 1.0)))
            curve.append(_record(corrected, beta_new, info, counter.gradient, saddle, minimum, masses))
            orbits.append(corrected.copy())
            steps.append({
                "step": attempt,
                "accepted": True,
                "angle": angle,
                "beta": float(beta_new),
                "residual": float(norm),
                "newton_iterations": int(info["newton_iterations"]),
                "corrector_iterations": int(info.get("corrector_iterations") or 0),
                "index": None if not info.get("index") else int(info["index"]["index"]),
                "lowest": None if not info.get("index") else info["index"]["lowest"],
            })
            coeff, beta = corrected, beta_new
            t_c, t_log = new_c, new_log
            factor = 2.0 if angle < 1e-4 else phi_target / angle
            step = attempt * min(2.0, max(0.5, factor))
            # A long arclength step walks onto a higher-index critical point.
            step = min(max(step, 0.02), 0.45)
            accepted = True
            break
        if not accepted:
            last = steps[-1].get("reason", "the temperature step was not accepted") if steps else "no step was accepted"
            for item in reversed(steps):
                if item.get("diagram"):
                    last = last + " " + _diagram_text(item["diagram"], beta)
                    break
            stalled = RuntimeError(
                f"continuation step was not accepted at "
                f"{1.0 / (KB_DEFAULT * beta):.3f} K: {last}"
            )
            stalled.beta = beta
            stalled.curve = curve
            stalled.orbit = coeff
            stalled.steps = steps
            stalled.orbits = orbits
            stalled.index_lost = lost
            raise stalled
    if beta < beta_final * (1.0 - 1.0e-8):
        last = steps[-1].get("reason", "the cosine sheet did not reach the temperature") if steps else "the cosine sheet did not reach the temperature"
        stalled = RuntimeError(
            f"continuation refused at {1.0 / (KB_DEFAULT * beta):.3f} K "
            f"before {t_final:.3f} K: {last}"
        )
        stalled.beta = beta
        stalled.curve = curve
        stalled.orbit = coeff
        stalled.steps = steps
        stalled.orbits = orbits
        stalled.index_lost = lost
        raise stalled
    return {
        "beta_c": float(beta_c),
        "omega": float(omega),
        "t_crossover": float(1.0 / (KB_DEFAULT * beta_c)),
        "curve": curve,
        "steps": steps,
        "gradients": int(counter.gradient),
        "hessians": int(counter.hessian),
        "orbit": coeff,
        "orbits": orbits,
        "sigma": float(sigma),
        "seconds": float(time.perf_counter() - started),
        "index_unchanged": bool(tracker.unchanged()),
        "index": int(tracker.expected) if tracker.expected is not None else None,
        "branch_symmetry": int(branch_symmetry),
    }


def independent_gradient_count(pes, saddle, masses, temperatures, tol, adjoint_tol, k_max):
    """Sum of gradient evaluations of a fresh solve at each temperature."""
    total = 0
    solved = []
    for temperature in temperatures:
        counter = CallCounter()
        beta = 1.0 / (KB_DEFAULT * float(temperature))
        coeff, info = solve_from_saddle(
            np.asarray(saddle["x"], dtype=np.float64),
            float(saddle["energy"]),
            np.asarray(saddle["hessian"], dtype=np.float64),
            np.asarray(masses, dtype=np.float64),
            beta, pes, counter, tol, adjoint_tol, k_max)
        total += counter.gradient
        solved.append({"temperature_K": float(temperature), "gradients": counter.gradient,
                       "cosines": int(coeff.shape[0]), "residual": info["residual"]})
    return {"gradients": int(total), "solves": solved}
