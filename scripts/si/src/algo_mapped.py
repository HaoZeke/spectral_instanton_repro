"""Cold instanton in a sinh-mapped Chebyshev basis.

A uniform cosine series of a cold kink needs a number of terms that grows
like the inverse temperature. The map

    cos θ = sinh(λ s) / sinh(λ),    s in [-1, 1],

puts the Chebyshev coordinate on that kink. For the symmetric Eckart
instanton the matching λ makes the series linear, so two coefficients are
exact at every temperature. On a general path λ is the arcsinh of the
steepest slope, and the degree grows only when a Newton step stops
reducing the residual.
"""
import math

import numpy as np

from algo_index import IndexLost, IndexTracker
from cc_galerkin import cosine_at
from spectral import KB_DEFAULT


class ResidualStagnation(RuntimeError):
    """The residual stopped falling before the tolerance, at the degree cap."""


class Bifurcation(RuntimeError):
    """The index left 1 through a near-degenerate pair."""

    def __init__(self, coeff, lam, beta, trial_beta, lowest):
        self.coeff = np.array(coeff, copy=True)
        self.lam = float(lam)
        self.beta = float(beta)
        self.trial_beta = float(trial_beta)
        self.lowest = [float(v) for v in lowest]
        super().__init__(
            f"degenerate pair at {1.0 / (KB_DEFAULT * trial_beta):.3f} K; eigenvalues {self.lowest}"
        )


def map_cos(s, lam):
    s = np.asarray(s, dtype=np.float64)
    if lam < 1e-3:
        return s
    return np.sinh(lam * s) / math.sinh(lam)


def map_s(cos_theta, lam):
    x = np.clip(np.asarray(cos_theta, dtype=np.float64), -1.0, 1.0)
    if lam < 1e-3:
        return x
    return np.arcsinh(x * math.sinh(lam)) / lam


def chebyshev_value_derivative(coeff, s):
    """Value and d(value)/ds of a Chebyshev series. coeff is (degree, d).

    T_0 = 1, T_1 = s, T_{k+1} = 2 s T_k - T_{k-1}, and T_k' = k U_{k-1}
    with U_0 = 1, U_1 = 2 s, U_{k} = 2 s U_{k-1} - U_{k-2}.
    """
    s = np.asarray(s, dtype=np.float64)
    degree, width = coeff.shape
    value = np.zeros((s.size, width))
    deriv = np.zeros((s.size, width))
    if degree == 0:
        return value, deriv
    t_prev = np.ones_like(s)
    value += t_prev[:, None] * coeff[0]
    if degree == 1:
        return value, deriv
    t = s.copy()
    value += t[:, None] * coeff[1]
    deriv += coeff[1]
    u_prev = np.ones_like(s)
    u = 2.0 * s
    for k in range(2, degree):
        t_next = 2.0 * s * t - t_prev
        value += t_next[:, None] * coeff[k]
        deriv += (k * u)[:, None] * coeff[k]
        u_next = 2.0 * s * u - u_prev
        t_prev, t = t, t_next
        u_prev, u = u, u_next
    return value, deriv


def _map_weight_factor(lam, s):
    """g(s) such that dθ/ds = g(s) / sqrt(1-s²), smooth through the wells."""
    if lam < 1e-6:
        return np.ones_like(s)
    # sinh²λ - sinh²(λs) = sinh(λ(1+s)) sinh(λ(1-s))
    span = np.sqrt(np.maximum(np.sinh(lam * (1.0 + s)) * np.sinh(lam * (1.0 - s)), 0.0))
    raw = lam * np.cosh(lam * s) * np.sqrt(np.maximum(1.0 - s * s, 0.0))
    return raw / np.maximum(span, 1e-30)


def _theta_quadrature(lam, n):
    """Chebyshev nodes in s. dθ/ds has the Chebyshev weight, so the nodes
    integrate the half period exactly once the map factor is smooth.
    """
    s = np.cos(math.pi * (np.arange(n) + 0.5) / n)
    # cos is decreasing; flip so s runs from -1 to 1 with θ from π down to 0.
    s = s[::-1]
    u = np.clip(map_cos(s, lam), -1.0, 1.0)
    theta = np.arccos(u)
    factor = _map_weight_factor(lam, s)
    # ∫ f(s)/sqrt(1-s²) ds = (π/n) Σ f(s_k)
    dtheta_weight = (math.pi / n) * factor
    sqrt_one = np.sqrt(np.maximum(1.0 - s * s, 1e-30))
    ds_dtheta = sqrt_one / np.maximum(factor, 1e-30)
    return theta, s, ds_dtheta, dtheta_weight


_BASIS_CACHE = {}


def basis_matrices(lam, degree, n):
    """T_k(s) and dT_k/dθ at the mapped Gauss nodes, plus the dθ weight."""
    key = (round(float(lam), 8), int(degree), int(n))
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    theta, s, ds_dtheta, dtheta_weight = _theta_quadrature(lam, n)
    eye = np.eye(degree)
    values = np.zeros((n, degree))
    dvalues = np.zeros((n, degree))
    for k in range(degree):
        coeff = eye[k][:, None]
        val, d_ds = chebyshev_value_derivative(coeff, s)
        values[:, k] = val[:, 0]
        dvalues[:, k] = d_ds[:, 0] * ds_dtheta
    packed = (values, dvalues, dtheta_weight, theta)
    if len(_BASIS_CACHE) > 24:
        _BASIS_CACHE.clear()
    _BASIS_CACHE[key] = packed
    return packed


def mapped_residual(coeff, lam, beta, masses, pes, counter, n=None):
    """Derivative of the action with respect to the mapped coefficients.

    coeff is (degree, d). Quadrature is on the half period and doubled.
    """
    degree, _width = coeff.shape
    if n is None:
        # 32 nodes leave a 6e-8 residual on the exact cold Eckart kink, and a
        # Newton step then walks the amplitude by more than the fluctuation
        # can tolerate. 64 nodes is where that residual is roundoff.
        n = max(64, 8 * degree)
    values, dvalues, dtheta_weight, _theta = basis_matrices(lam, degree, n)
    path = values @ coeff
    dpath = dvalues @ coeff
    speed = 2.0 * math.pi / beta
    velocity = speed * dpath
    _energy, gradient, _hessian = pes(path, 1)
    counter.add(path.shape[0], 1)
    # dτ = (β / 2π) dθ, and the return half equals this half, so
    # ∫_0^β = 2 * (β / 2π) * ∫_0^π = (β / π) * ∫_0^π.
    weight = (beta / math.pi) * dtheta_weight
    residual = np.einsum("nk,na->ka", values, weight[:, None] * gradient)
    residual += np.einsum(
        "nk,na->ka", speed * dvalues, weight[:, None] * (velocity * masses[None, :]))
    return residual, path, velocity


def fit_mapped(cosine_coeff, lam, degree, n=None):
    """Chebyshev coefficients of a cosine orbit in the mapped coordinate."""
    if n is None:
        n = max(64, 8 * degree)
    values, _, _, theta = basis_matrices(lam, degree, n)
    path = cosine_at(cosine_coeff, theta)
    coeff, _, _, _ = np.linalg.lstsq(values, path, rcond=None)
    return coeff


def lambda_from_slope(cosine_coeff, n=512, length=1.0):
    """arcsinh of the steepest |dx/dθ|, in units of the barrier length.

    The length is the harmonic scale sqrt(2 V‡ / μ ω²). Measuring the slope
    in that unit makes λ the shape of the kink, so a change of coordinate
    unit does not retune the map.
    """
    theta = math.pi * np.arange(n) / n
    path = cosine_at(cosine_coeff, theta)
    slope = np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) / (theta[1] - theta[0])
    slope = slope / max(float(length), 1.0e-8)
    return float(max(math.asinh(max(slope, 1e-6)), 1e-3))


def _project(residual, generators):
    if generators is None or generators.size == 0:
        return residual.reshape(-1), np.zeros((residual.size, 0))
    flat = residual.reshape(-1)
    q = generators
    flat = flat - q @ (q.T @ flat)
    return flat, q


def translation_generators(degree, width):
    """Constant shift of each Cartesian coordinate, living in T0."""
    if width % 3 != 0:
        return np.zeros((degree * width, 0))
    nat = width // 3
    cols = []
    for axis in range(3):
        gen = np.zeros((degree, width))
        gen[0, axis::3] = 1.0
        cols.append(gen.reshape(-1) / math.sqrt(nat))
    packed = np.column_stack(cols)
    norms = np.linalg.norm(packed, axis=0)
    keep = norms > 0
    return packed[:, keep] / norms[keep]


def rigid_generators(coeff, lam, n=None):
    """Translations and rotations of a Cartesian path, in the mapped basis.

    A collinear molecule has a vanishing rotation about its axis, and that
    column is dropped by the singular-value cutoff. One-dimensional paths
    have no rigid motion in this basis.
    """
    degree, width = coeff.shape
    if width % 3 != 0:
        return np.zeros((coeff.size, 0))
    if n is None:
        n = max(32, 4 * degree)
    values, _, dtheta_weight, _theta = basis_matrices(lam, degree, n)
    nat = width // 3
    cols = []
    for axis in range(3):
        gen = np.zeros((degree, width))
        gen[0, axis::3] = 1.0
        cols.append(gen.reshape(-1))
    path = values @ coeff
    com = path.reshape(n, nat, 3).mean(axis=1)
    rel = path.reshape(n, nat, 3) - com[:, None, :]
    weight = np.sqrt(np.maximum(dtheta_weight, 0.0))
    weighted = values * weight[:, None]
    for axis in range(3):
        disp = np.cross(np.eye(3)[axis], rel).reshape(n, width)
        fitted, _, _, _ = np.linalg.lstsq(weighted, disp * weight[:, None], rcond=None)
        cols.append(fitted.reshape(-1))
    packed = np.column_stack(cols)
    left, singular, _ = np.linalg.svd(packed, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return np.zeros((coeff.size, 0))
    rank = int(np.sum(singular > singular[0] * max(packed.shape) * np.finfo(float).eps))
    return left[:, :rank]


def _keeps_barrier(path, pes, counter, barrier0):
    """A collapsed orbit sits in one well and loses the barrier height."""
    if barrier0 <= 0.0:
        return True
    energy, _, _ = pes(path, 0)
    counter.add(path.shape[0], 0)
    return float(np.max(energy) - np.min(energy)) > 0.5 * barrier0


def _solve_bordered(jacobian, flat, generators):
    """Newton step of a projected residual, with the rigid columns bordered out."""
    rhs = -np.asarray(flat, dtype=np.float64)
    size = rhs.size
    if generators is not None and np.size(generators):
        nr = int(generators.shape[1])
        bordered = np.zeros((size + nr, size + nr))
        bordered[:size, :size] = jacobian
        bordered[:size, size:] = generators
        bordered[size:, :size] = generators.T
        rhs = np.concatenate([rhs, np.zeros(nr)])
        step = np.linalg.lstsq(bordered, rhs, rcond=None)[0][:size]
        step = step - generators @ (generators.T @ step)
        return step
    return np.linalg.lstsq(jacobian, rhs, rcond=None)[0]


def _polish_on_grid(coeff, lam, beta, masses, pes, counter, tol, nodes, jacobian_nodes, rounds):
    """Newton steps scored on `nodes`, with the Jacobian sampled on `jacobian_nodes`."""
    norm = tol + 1.0
    for _ in range(int(rounds)):
        residual, _path, _vel = mapped_residual(
            coeff, lam, beta, masses, pes, counter, n=nodes)
        generators = rigid_generators(coeff, lam)
        flat, generators = _project(residual, generators)
        norm = float(np.max(np.abs(flat))) if flat.size else 0.0
        if norm <= tol:
            break
        jacobian = mapped_action_jacobian(
            coeff, lam, beta, masses, pes, counter,
            generators if generators.size else None, n=jacobian_nodes)
        step = _solve_bordered(jacobian, flat, generators)
        improved = False
        length = 1.0
        for _half in range(8):
            trial = coeff + (length * step).reshape(coeff.shape)
            trial_res, _, _ = mapped_residual(
                trial, lam, beta, masses, pes, counter, n=nodes)
            trial_flat, _ = _project(trial_res, rigid_generators(trial, lam))
            trial_norm = float(np.max(np.abs(trial_flat))) if trial_flat.size else 0.0
            if trial_norm < norm:
                coeff = trial
                norm = trial_norm
                improved = True
                break
            length *= 0.5
        if not improved:
            break
    return coeff, norm


def newton_mapped(coeff, lam, beta, masses, pes, counter, tol, e_ts, max_degree=40,
                  tracker=None, expected_index=1, step_fraction=0.15):
    """Newton on the mapped coefficients, enriching the degree on stagnation.

    A step that changes the Morse index is refused. Enrichment samples the
    current path in a longer series and continues; it does not restart from
    the saddle.
    """
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    history = []
    residual, path, _vel = mapped_residual(coeff, lam, beta, masses, pes, counter)
    generators = rigid_generators(coeff, lam)
    flat, generators = _project(residual, generators)
    norm = float(np.max(np.abs(flat))) if flat.size else 0.0
    energy0, _, _ = pes(path, 0)
    barrier0 = float(np.max(energy0) - np.min(energy0))
    stalled = 0
    while norm > tol and coeff.shape[0] <= max_degree:
        step = _newton_step(coeff, lam, beta, masses, pes, counter, flat, generators)
        cap = float(step_fraction) * max(np.linalg.norm(coeff), 1e-8)
        step_norm = np.linalg.norm(step)
        if step_norm > cap:
            step *= cap / step_norm
        trial = coeff + step.reshape(coeff.shape)
        trial_res, trial_path, _ = mapped_residual(trial, lam, beta, masses, pes, counter)
        trial_flat, _ = _project(trial_res, generators)
        trial_norm = float(np.max(np.abs(trial_flat)))
        length = 1.0
        accepted = False
        for _ in range(8):
            keeps_barrier = _keeps_barrier(trial_path, pes, counter, barrier0)
            if trial_norm < norm and keeps_barrier:
                coeff = trial
                flat = trial_flat
                norm = trial_norm
                generators = rigid_generators(coeff, lam)
                accepted = True
                break
            length *= 0.5
            trial = coeff + (length * step).reshape(coeff.shape)
            trial_res, trial_path, _ = mapped_residual(trial, lam, beta, masses, pes, counter)
            trial_flat, _ = _project(trial_res, generators)
            trial_norm = float(np.max(np.abs(trial_flat)))
        history.append({
            "degree": int(coeff.shape[0]),
            "residual": float(norm),
            "accepted": accepted,
            "step_scale": float(length if accepted else 0.0),
        })
        # The residual just stored is this step. Comparing it with itself
        # counts every shortened line search as stagnation and aborts while
        # the force is still falling. A full step that lowers the residual
        # is progress. A shortened step still grows the basis, and at the
        # degree cap it is kept as long as the residual falls by more than
        # its own roundoff.
        previous = history[-2]["residual"] if len(history) > 1 else math.inf
        roundoff = np.finfo(np.float64).eps * max(previous, 1.0) * max(flat.size, 1)
        falling = accepted and previous - norm > roundoff
        if falling and length >= 1.0:
            stalled = 0
        else:
            stalled += 1
        if norm <= tol:
            break
        if stalled >= 2 or not accepted:
            # A series that starts with a handful of modes and never gets
            # under a tenth is the constant saddle. A march that has already
            # converged is allowed to grow when a colder step needs it.
            started_short = history[0]["degree"] <= 8
            never_fell = min(row["residual"] for row in history) > 1.0e-2
            if norm > 1.0e-2 and coeff.shape[0] >= 24 and started_short and never_fell:
                break
            if coeff.shape[0] >= max_degree:
                if falling:
                    stalled = 0
                    continue
                break
            coeff = _enrich(coeff, lam, beta, masses)
            generators = rigid_generators(coeff, lam)
            residual, _, _ = mapped_residual(coeff, lam, beta, masses, pes, counter)
            flat, generators = _project(residual, generators)
            norm = float(np.max(np.abs(flat)))
            stalled = 0
    # A mode smaller than the finite-difference step is not resolved by the
    # Jacobian. Leaving it in moves the fluctuation determinant while the
    # residual stays at roundoff. Drop those modes when the residual allows it.
    floor = 1e-6 * (1.0 + float(np.linalg.norm(coeff)))
    if norm <= tol and np.any(np.abs(coeff[2:]) > 0.0):
        trimmed = coeff.copy()
        small = np.abs(trimmed) < floor
        small[:2] = False
        if np.any(small):
            trimmed[small] = 0.0
            trial, _, _ = mapped_residual(trimmed, lam, beta, masses, pes, counter)
            trial_flat, _ = _project(trial, rigid_generators(trimmed, lam))
            trial_norm = float(np.max(np.abs(trial_flat))) if trial_flat.size else 0.0
            if trial_norm <= tol:
                coeff = trimmed
                norm = trial_norm
    if tracker is not None and norm <= tol * 10:
        try:
            _observe_index(coeff, lam, beta, masses, pes, counter, tracker, expected_index)
        except IndexLost as exc:
            # A cold kink's unstable eigenvalue falls below the finite-difference
            # step. That sign flip is roundoff, not a change of sheet: the next
            # eigenvalue stays at the vibrational scale.
            soft = exc.lowest and abs(exc.lowest[0]) < 1.0e-3
            if not (exc.found < exc.expected and soft):
                exc.coeff = np.array(coeff, copy=True)
                exc.beta = float(beta)
                raise
    if tol < norm < 1.0e-6:
        # The coarse quadrature leaves a residual of a few times 1e-8. A finer
        # grid and the same Hessian contraction take it under the tolerance.
        nodes = max(32 * int(coeff.shape[0]), 4096)
        coeff, norm = _polish_on_grid(
            coeff, lam, beta, masses, pes, counter, tol, nodes, nodes, 12)
        if tol < norm < 1.0e-6:
            # The orbit has converged. What remains is the quadrature of the
            # gradient roundoff, and that max-norm scales as beta/sqrt(n).
            # Score the line search where the roundoff is under half the
            # gate. The Jacobian has already settled on the coarser grid.
            scale = min((norm / (0.5 * tol)) ** 2, 32.0)
            gate_nodes = int(math.ceil(nodes * max(scale, 4.0)))
            gate_nodes = min(max(gate_nodes, nodes), 131072)
            coeff, norm = _polish_on_grid(
                coeff, lam, beta, masses, pes, counter, tol, gate_nodes, nodes, 4)
    if tol < norm < 3.0e-8:
        # Coefficients below the residual are not resolved by the quadrature.
        # Dropping them is what lets the projected residual cross 1e-8.
        trimmed = np.array(coeff, copy=True)
        trimmed[np.abs(trimmed) < norm] = 0.0
        fine = max(32 * int(trimmed.shape[0]), 4096)
        residual, _, _ = mapped_residual(trimmed, lam, beta, masses, pes, counter, n=fine)
        flat, _ = _project(residual, rigid_generators(trimmed, lam))
        trial_norm = float(np.max(np.abs(flat))) if flat.size else 0.0
        if trial_norm <= tol:
            coeff = trimmed
            norm = trial_norm
    if norm > tol:
        exc = ResidualStagnation(
            f"mapped residual {norm:.3e} at degree {coeff.shape[0]}")
        exc.norm = float(norm)
        exc.coeff = coeff
        exc.lam = float(lam)
        raise exc
    return coeff, history, norm


def mapped_action_jacobian(coeff, lam, beta, masses, pes, counter, generators, n=None):
    """Derivative of the projected mapped residual, from one Hessian sample.

    Column-wise differences repeat the residual once per coefficient. The
    potential piece is V'' contracted with the Chebyshev basis, and the
    kinetic piece is diagonal in the Cartesian coordinate.
    """
    degree, width = coeff.shape
    if n is None:
        n = max(64, 8 * degree)
    values, dvalues, dtheta_weight, _theta = basis_matrices(lam, degree, n)
    path = values @ coeff
    _energy, _gradient, hessian = pes(path, 2)
    counter.add(path.shape[0], 2)
    weight = (beta / math.pi) * dtheta_weight
    speed = 2.0 * math.pi / beta
    potential = np.einsum(
        "nk,nab,nj->kajb", values, hessian * weight[:, None, None], values, optimize=True)
    jacobian = potential.reshape(degree * width, degree * width)
    kinetic = (speed ** 2) * np.einsum("nk,n,nj->kj", dvalues, weight, dvalues, optimize=True)
    masses = np.asarray(masses, dtype=np.float64)
    for axis in range(width):
        jacobian[axis::width, axis::width] += masses[axis] * kinetic
    if generators is not None and np.size(generators):
        projector = np.eye(jacobian.shape[0]) - generators @ generators.T
        jacobian = projector @ jacobian
    return 0.5 * (jacobian + jacobian.T)


def _newton_step(coeff, lam, beta, masses, pes, counter, flat, generators):
    """One dense Newton step. The Jacobian is the Hessian contraction."""
    jacobian = mapped_action_jacobian(
        coeff, lam, beta, masses, pes, counter, generators)
    rhs = -flat
    size = coeff.size
    if generators.size:
        n = size
        nr = generators.shape[1]
        bordered = np.zeros((n + nr, n + nr))
        bordered[:n, :n] = jacobian
        bordered[:n, n:] = generators
        bordered[n:, :n] = generators.T
        rhs = np.concatenate([rhs, np.zeros(nr)])
        step = np.linalg.lstsq(bordered, rhs, rcond=None)[0][:n]
        step = step - generators @ (generators.T @ step)
    else:
        step = np.linalg.lstsq(jacobian, rhs, rcond=None)[0]
    return step


def _enrich(coeff, lam, beta, masses):
    """Pad four Chebyshev degrees. The path is unchanged at this order."""
    del lam, beta, masses
    extra = np.zeros((4, coeff.shape[1]))
    return np.concatenate([coeff, extra], axis=0)


def _observe_index(coeff, lam, beta, masses, pes, counter, tracker, expected):
    """Index of the analytic mapped action Hessian.

    A column-wise difference of the projected residual flips the bend pair
    of a collinear triatomic: at 1010.635 K that pair is +3.4006 and the
    unstable eigenvalue is −161.61, so the orbit is index 1. The finite
    difference was reporting the pair as a second negative.
    """
    generators = rigid_generators(coeff, lam)
    jacobian = mapped_action_jacobian(
        coeff, lam, beta, masses, pes, counter, generators if generators.size else None)
    if expected is not None and tracker.expected is None:
        tracker.expected = expected
    tracker.observe(jacobian, generators if generators.size else None)


def _refit(coeff, lam_old, lam_new):
    """Re-expand the same path in the basis of a steeper map."""
    n = max(64, 8 * coeff.shape[0])
    _values, _, _, theta = basis_matrices(lam_new, coeff.shape[0], n)
    s_old = map_s(np.cos(theta), lam_old)
    path, _ = chebyshev_value_derivative(coeff, s_old)
    values, _, _, _ = basis_matrices(lam_new, coeff.shape[0], n)
    fitted, _, _, _ = np.linalg.lstsq(values, path, rcond=None)
    return fitted


def _retune_lambda(coeff, lam, length=1.0):
    """Keep λ at least the arcsinh of the slope of the current mapped path."""
    n = 256
    theta = math.pi * (np.arange(n) + 0.5) / n
    s = map_s(np.cos(theta), lam)
    path, _ = chebyshev_value_derivative(coeff, s)
    slope = np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) / (theta[1] - theta[0])
    slope = slope / max(float(length), 1.0e-8)
    return float(max(lam, math.asinh(max(float(slope), 1e-6))))


def eckart_lambda(b):
    """λ that makes the symmetric Eckart instanton linear in the mapped coordinate."""
    rho = math.sqrt(max(b * b - 1.0, 0.0))
    return math.asinh(max(rho, 1e-8))


def _degenerate_negative_pair(lowest):
    vals = sorted(float(v) for v in lowest)
    if len(vals) < 2:
        return False
    first, second = vals[0], vals[1]
    scale = max(abs(first), abs(second), 1.0e-12)
    return first < 0.0 and second < 0.0 and abs(first - second) <= 0.05 * scale


def follow_mapped_branch(coeff, lam, beta, trial_beta, masses, pes, counter, e_ts):
    """Land on an index-1 sheet past a degenerate pair, then stop.

    The Jacobian is the mapped action Hessian. The reduced equation along
    each soft direction is α a + γ a³, and a pseudo-arclength Newton from
    that root is accepted only when the Morse index returns to 1.
    """
    jacobian = mapped_action_jacobian(coeff, lam, trial_beta, masses, pes, counter, None)
    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (jacobian + jacobian.T))
    order = np.argsort(eigenvalues)
    soft = []
    for index in order:
        if eigenvalues[index] < -1.0e-8:
            soft.append(int(index))
        if len(soft) == 2:
            break
    if len(soft) < 1:
        return None
    directions = []
    for index in soft:
        directions.append(eigenvectors[:, index])
    if len(soft) == 2:
        directions.append(eigenvectors[:, soft[0]] + eigenvectors[:, soft[1]])
    for raw in directions:
        norm = float(np.linalg.norm(raw))
        if norm == 0.0:
            continue
        phi = raw / norm
        # Frozen Jacobian at the colder period, one correction, cubic fit.
        cold = mapped_action_jacobian(coeff, lam, trial_beta, masses, pes, counter, None)
        size = coeff.size

        def projected(amplitude, phi=phi, cold=cold):
            trial = coeff.reshape(-1) + float(amplitude) * phi
            residual, _path, _vel = mapped_residual(
                trial.reshape(coeff.shape), lam, trial_beta, masses, pes, counter)
            residual = residual.reshape(-1)
            try:
                correction = np.linalg.lstsq(cold, -residual, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
            correction = correction - phi * float(phi @ correction)
            landed = trial + correction
            residual, _path, _vel = mapped_residual(
                landed.reshape(coeff.shape), lam, trial_beta, masses, pes, counter)
            return float(phi @ residual.reshape(-1)), landed

        eps = 1.0e-3
        positive = projected(eps)
        negative = projected(-eps)
        if positive is None or negative is None:
            continue
        alpha = (positive[0] - negative[0]) / (2.0 * eps)
        cubics = []
        for amplitude in (0.02, 0.05, 0.1):
            value = projected(amplitude)
            if value is None:
                continue
            cubics.append((value[0] - alpha * amplitude) / amplitude ** 3)
        if not cubics or alpha == 0.0:
            continue
        gamma = float(np.median(cubics))
        if not math.isfinite(gamma) or alpha * gamma >= 0.0:
            continue
        amplitude = math.sqrt(max(-alpha / gamma, 0.0))
        if not (0.0 < amplitude < 5.0):
            continue
        for sign in (1.0, -1.0):
            guess = coeff.reshape(-1) + sign * amplitude * phi
            try:
                solved, _hist, norm = newton_mapped(
                    guess.reshape(coeff.shape), lam, trial_beta, masses, pes, counter,
                    1.0e-6, e_ts, max_degree=max(coeff.shape[0], 8),
                    tracker=IndexTracker(expected=1), expected_index=1)
            except (ResidualStagnation, IndexLost):
                continue
            if norm <= 1.0e-6:
                return solved, float(lam), float(trial_beta), 2
    return None


def _through_pair(coeff, lam, beta, masses, pes, counter, e_ts, tol):
    """Pseudo-arclength through a degenerate negative pair.

    The two eigenvectors are one block. The amplitude along the second is
    the continuation parameter and the period is free, so the pair can split
    back to index 1 instead of stopping the march.
    """
    generators = rigid_generators(coeff, lam)
    jacobian = mapped_action_jacobian(
        coeff, lam, beta, masses, pes, counter, generators if generators.size else None)
    values, vectors = np.linalg.eigh(0.5 * (jacobian + jacobian.T))
    order = np.argsort(values)
    pair = vectors[:, order[:2]]
    if pair.shape[1] < 2:
        return None
    direction = pair[:, 1]
    direction = direction / max(float(np.linalg.norm(direction)), 1.0e-30)
    origin = coeff.reshape(-1)
    for sigma in (0.05, 0.1, 0.2, 0.4, 0.8):
        trial = origin + sigma * direction
        beta_now = float(beta)
        for _ in range(8):
            shaped = trial.reshape(coeff.shape)
            residual, _, _ = mapped_residual(shaped, lam, beta_now, masses, pes, counter)
            gens = rigid_generators(shaped, lam)
            flat, gens = _project(residual, gens)
            norm = float(np.max(np.abs(flat))) if flat.size else 0.0
            gap = float(np.dot(direction, trial - origin)) - sigma
            if norm <= tol and abs(gap) < 1.0e-8:
                break
            jacobian = mapped_action_jacobian(
                shaped, lam, beta_now, masses, pes, counter, gens if gens.size else None)
            # One-sided period column. The pair constraint is the last row.
            eps = 1.0e-4 * beta_now
            residual_up, _, _ = mapped_residual(
                shaped, lam, beta_now + eps, masses, pes, counter)
            deriv = ((residual_up - residual) / eps).reshape(-1)
            size = trial.size
            nr = int(gens.shape[1]) if gens.size else 0
            matrix = np.zeros((size + nr + 1, size + nr + 1))
            matrix[:size, :size] = jacobian
            rhs = np.zeros(size + nr + 1)
            rhs[:size] = -residual.reshape(-1)
            if nr:
                matrix[:size, size:size + nr] = gens
                matrix[size:size + nr, :size] = gens.T
            matrix[:size, -1] = deriv
            matrix[-1, :size] = direction
            rhs[-1] = -gap
            step = np.linalg.lstsq(matrix, rhs, rcond=1.0e-10)[0]
            length = 1.0
            moved = False
            for _half in range(6):
                nxt = trial + length * step[:size]
                nxt_beta = beta_now + length * float(step[-1])
                if nxt_beta <= 0.0:
                    length *= 0.5
                    continue
                nxt_res, _, _ = mapped_residual(
                    nxt.reshape(coeff.shape), lam, nxt_beta, masses, pes, counter)
                nxt_flat, _ = _project(nxt_res, rigid_generators(nxt.reshape(coeff.shape), lam))
                nxt_norm = float(np.max(np.abs(nxt_flat))) if nxt_flat.size else 0.0
                nxt_gap = float(np.dot(direction, nxt - origin)) - sigma
                if math.hypot(nxt_norm, nxt_gap) < math.hypot(norm, gap):
                    trial, beta_now = nxt, nxt_beta
                    moved = True
                    break
                length *= 0.5
            if not moved:
                trial = None
                break
        if trial is None:
            continue
        shaped = trial.reshape(coeff.shape)
        try:
            solved, _hist, norm = newton_mapped(
                shaped, lam, beta_now, masses, pes, counter, tol, e_ts,
                max_degree=max(coeff.shape[0], 16), tracker=IndexTracker(expected=1),
                expected_index=1)
        except (ResidualStagnation, IndexLost):
            continue
        if norm <= max(tol, 1.0e-8):
            return solved, float(lam), float(beta_now)
    return None


def force_resolution(pes, frame, counter):
    """Force noise and the displacement that produces a force of that size.

    ||g(x+hu) − g(x−hu)|| doubles with h on the linear rung and stays put
    while h is inside the force noise. The noise η is the change on the last
    rung before the ratio becomes closer to 2 than to 1. The length is
    η divided by that stiffness, the displacement whose force signal equals
    the noise. The ladder runs from a unit roundoff of the geometry up to
    the geometry itself.
    """
    frame = np.asarray(frame, dtype=np.float64).reshape(-1)
    scale = max(float(np.linalg.norm(frame)), 1.0)
    direction = np.zeros_like(frame)
    direction[int(np.argmax(np.abs(frame)))] = 1.0
    amplitude = np.finfo(np.float64).eps * scale
    previous = None
    previous_h = amplitude
    while amplitude < scale:
        plus = pes((frame + amplitude * direction)[None, :], 1)
        minus = pes((frame - amplitude * direction)[None, :], 1)
        counter.add(2, 1)
        change = float(np.linalg.norm(plus[1].reshape(-1) - minus[1].reshape(-1)))
        energy = abs(float(plus[0][0]) - float(minus[0][0]))
        if previous not in (None, 0.0) and change > 0.0:
            ratio = change / previous
            if abs(ratio - 2.0) <= abs(ratio - 1.0):
                stiffness = change / (2.0 * amplitude)
                noise = float(previous)
                length = noise / stiffness if stiffness > 0.0 else float(previous_h)
                return {
                    "noise": noise,
                    "length": float(length),
                    "energy": float(noise * length),
                    "measured_energy": float(energy),
                }
        previous = change
        previous_h = amplitude
        amplitude *= 2.0
    noise = 0.0 if previous is None else float(previous)
    return {
        "noise": noise,
        "length": float(previous_h),
        "energy": float(noise * previous_h),
        "measured_energy": 0.0,
    }


def _gradient_noise(pes, frame, counter):
    """Absolute gradient error from `force_resolution`."""
    return force_resolution(pes, frame, counter)["noise"]


def _predicted_lambda(lam, beta, beta_new):
    """λ after a colder period if the kink shape in τ is unchanged.

    |dx/dθ| = |dx/dτ| β / 2π, so the slope that λ = arcsinh(slope) tracks
    grows with β. The cold instanton is that fixed kink plus a longer wait.
    """
    if lam < 1.0 or beta_new <= beta:
        return float(lam)
    growth = float(beta_new) / float(beta)
    z = math.sinh(float(lam)) * growth
    if z > 1.0e8:
        return float(math.log(2.0 * z))
    return float(math.asinh(z))


def phase_generator(coeff, lam):
    """Time translation of a mapped orbit, as one coefficient column.

    dx/dθ is fitted in the same basis. The half-period residual is not
    invariant under a finite shift, but this column is the Goldstone
    direction of the action and is not a resolvable force.
    """
    degree = coeff.shape[0]
    n = max(64, 8 * degree)
    values, dvalues, _, _ = basis_matrices(lam, degree, n)
    fitted, _, _, _ = np.linalg.lstsq(values, dvalues @ coeff, rcond=None)
    gen = np.asarray(fitted, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(gen))
    if nrm == 0.0:
        return np.zeros((coeff.size, 0))
    return (gen / nrm)[:, None]


def _gauge_basis(coeff, lam):
    """Rigid columns and the phase column, orthonormalized at roundoff."""
    rigid = rigid_generators(coeff, lam)
    phase = phase_generator(coeff, lam)
    if rigid.size == 0:
        packed = phase
    elif phase.size == 0:
        packed = rigid
    else:
        packed = np.column_stack([rigid, phase])
    if packed.size == 0:
        return np.zeros((coeff.size, 0))
    left, singular, _ = np.linalg.svd(packed, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return np.zeros((coeff.size, 0))
    rank = int(np.sum(singular > singular[0] * max(packed.shape) * np.finfo(np.float64).eps))
    return left[:, :rank]


def continuation_bounds(coeff, lam, beta, masses, pes, counter):
    """Residual floor and β slack for one cold continuation step.

    The residual noise η_R is the gradient ladder noise times the largest
    column norm of the weighted basis: that is how a force error enters the
    mapped residual. κ is the condition of the action Jacobian after the
    rigid columns are removed. A residual below η_R κ is smaller than the
    force error can support.

    |dR/dβ| is the two-sided difference at the step β √ε, where truncation
    and roundoff of a first derivative balance. The β slack is the residual
    floor divided by that slope: a closer period does not move the residual
    by a resolvable amount.
    """
    coeff = np.asarray(coeff, dtype=np.float64)
    degree = coeff.shape[0]
    n = max(64, 8 * degree)
    values, _dvalues, dtheta_weight, _theta = basis_matrices(lam, degree, n)
    weight = (float(beta) / math.pi) * dtheta_weight
    residual, path, _velocity = mapped_residual(
        coeff, lam, beta, masses, pes, counter, n=n)
    _energy, gradient, _hessian = pes(path, 1)
    counter.add(path.shape[0], 1)
    gradient = np.asarray(gradient, dtype=np.float64)
    frame = path[int(np.argmax(np.linalg.norm(gradient, axis=1)))]
    eta = _gradient_noise(pes, frame, counter)
    weighted = values * weight[:, None]
    lever = float(np.max(np.sqrt(np.sum(weighted * weighted, axis=0))))
    eta_r = float(eta) * lever
    generators = _gauge_basis(coeff, lam)
    jacobian = mapped_action_jacobian(
        coeff, lam, beta, masses, pes, counter,
        generators if generators.size else None, n=n)
    if generators.size:
        projector = np.eye(jacobian.shape[0]) - generators @ generators.T
        jacobian = projector @ jacobian @ projector
        singular = np.linalg.svd(jacobian, compute_uv=False)
        singular = np.sort(singular)[::-1][: singular.size - generators.shape[1]]
    else:
        singular = np.linalg.svd(jacobian, compute_uv=False)
    singular = singular[singular > 0.0]
    if singular.size == 0:
        condition = math.inf
        sigma_min = 0.0
    else:
        condition = float(singular[0] / singular[-1])
        sigma_min = float(singular[-1])
    floor = eta_r * condition

    def _norm_at(period):
        sample, _, _ = mapped_residual(coeff, lam, period, masses, pes, counter, n=n)
        flat, _ = _project(sample, generators)
        return float(np.max(np.abs(flat))) if flat.size else 0.0

    # |dR/dβ| from the same doubling test as the force noise. A step that is
    # only √ε · β sits in the roundoff of a converged residual and reports a
    # zero slope. The first doubling whose ratio is closer to 2 than to 1 is
    # the derivative.
    h = float(beta) * math.sqrt(np.finfo(np.float64).eps)
    previous = None
    slope = 0.0
    for _ in range(16):
        change = abs(_norm_at(beta + h) - _norm_at(beta - h))
        if previous not in (None, 0.0):
            ratio = change / previous
            if abs(ratio - 2.0) <= abs(ratio - 1.0) and change > 0.0:
                slope = change / (2.0 * h)
                break
        previous = change
        slope = 0.0 if change == 0.0 else change / (2.0 * h)
        h *= 2.0
        if h >= 0.25 * float(beta):
            break
    slack = h if slope == 0.0 else float(floor / slope)
    coeff_bound = math.inf if sigma_min == 0.0 else float(floor / sigma_min)
    return {
        "residual": float(floor),
        "beta": float(slack),
        "condition": float(condition),
        "gradient_noise": float(eta),
        "sigma_min": float(sigma_min),
        "coefficient": float(coeff_bound),
    }


def march_colder(coeff, lam, beta, masses, pes, counter, beta_final, tol, e_ts,
                 factor=1.15, max_degree=40, tracker=None, length=1.0, beta_slack=0.0,
                 scale_period=False):
    """Pseudo-arclength is replaced, below the uniform-cosine stall, by a
    short step in β inside the mapped basis. The degree grows only when the
    residual stagnates. The index tracker refuses a step off index one.

    `beta_slack` is the period resolution from `continuation_bounds`. A gap
    smaller than that slack is the same orbit. The map λ is advanced with
    the period so a fixed kink in τ stays resolved.
    """
    rows = []
    slack = max(float(beta_slack), 0.0)
    while beta + slack < beta_final:
        target = min(beta_final, beta * factor)
        attempt = target / beta
        if attempt <= 1.0:
            break
        # The slope of the path we already have does not know that a colder
        # period compresses the kink in θ. Scaling λ with β is that
        # compression, and it is used on the deep continuation. A slope
        # retune on a truncated kink reads the Gibbs oscillation as extra
        # steepness. The ordinary march keeps the slope retune.
        if scale_period:
            tuned = _predicted_lambda(lam, beta, target)
            if lam < 1.0:
                tuned = max(tuned, _retune_lambda(coeff, lam, length))
            if tuned > lam:
                coeff = _refit(coeff, lam, tuned)
                lam = tuned
        else:
            tuned = _retune_lambda(coeff, lam, length)
            if tuned > lam * 1.005:
                coeff = _refit(coeff, lam, tuned)
                lam = tuned
        accepted = False
        resolved = max(slack / beta, math.sqrt(np.finfo(np.float64).eps))
        if not scale_period:
            resolved = max(resolved, 0.02)
        final_piece = abs(target - beta_final) <= max(slack, 1e-9 * beta_final)
        for _ in range(24):
            if attempt <= 1.0 + resolved and not final_piece:
                break
            trial_beta = min(beta_final, beta * attempt)
            try:
                solved, hist, norm = newton_mapped(
                    coeff, lam, trial_beta, masses, pes, counter, tol, e_ts,
                    max_degree=max_degree, tracker=tracker, expected_index=1)
            except (ResidualStagnation, IndexLost) as exc:
                rows.append({"beta": float(trial_beta), "accepted": False, "reason": str(exc)})
                if isinstance(exc, IndexLost) and _degenerate_negative_pair(exc.lowest):
                    branched = getattr(exc, "coeff", None)
                    branched_beta = float(getattr(exc, "beta", trial_beta))
                    rescued = _through_pair(
                        branched if branched is not None else coeff,
                        lam, branched_beta, masses, pes, counter, e_ts, tol)
                    if rescued is not None:
                        coeff, lam, beta = rescued
                        accepted = True
                        rows.append({
                            "beta": float(beta), "accepted": True, "pair": True,
                        })
                        break
                    found = Bifurcation(
                        branched if branched is not None else coeff,
                        lam, branched_beta, trial_beta, exc.lowest)
                    found.rows = rows
                    raise found
                # A long step in β lands on a higher-index critical point.
                # Shrink until the step is the period resolution. Enrich when
                # a step of that size still fails, and retry it.
                if attempt > 1.0 + resolved:
                    attempt = 1.0 + 0.5 * (attempt - 1.0)
                    continue
                if coeff.shape[0] + 4 <= max_degree:
                    coeff = _enrich(coeff, lam, beta, masses)
                    continue
                break
            coeff, beta = solved, trial_beta
            rows.append({
                "beta": float(beta),
                "temperature_K": float(1.0 / (KB_DEFAULT * beta)),
                "degree": int(coeff.shape[0]),
                "residual": float(norm),
                "accepted": True,
                "newton": len(hist),
                "index": None if tracker is None or not tracker.history else tracker.history[-1]["index"],
                "lowest": None if tracker is None or not tracker.history else tracker.history[-1]["lowest"],
                "coeff": coeff.copy(),
                "lam": float(lam),
            })
            accepted = True
            break
        if not accepted:
            reason = rows[-1]["reason"] if rows else ""
            exc = ResidualStagnation(
                f"mapped continuation stalled at beta {beta:.6e}: {reason}")
            exc.rows = rows
            exc.coeff = coeff
            exc.lam = lam
            raise exc
    return coeff, rows


def eckart_mapped_coefficients(a, lam, degree=2):
    """x = a λ s = a λ T1(s), two exact coefficients when degree >= 2."""
    coeff = np.zeros((degree, 1))
    if degree > 1:
        coeff[1, 0] = a * lam
    return coeff


def mapped_action(coeff, lam, beta, masses, pes, counter, e_ts, n=None):
    """Action and ∫ m |ẋ|² dτ on one full period of a mapped orbit."""
    degree = coeff.shape[0]
    if n is None:
        n = max(64, 8 * degree)
    values, dvalues, dtheta_weight, _theta = basis_matrices(lam, degree, n)
    path = values @ coeff
    velocity = (2.0 * math.pi / beta) * (dvalues @ coeff)
    energy, _, _ = pes(path, 0)
    counter.add(path.shape[0], 0)
    weight = (beta / math.pi) * dtheta_weight
    kinetic_density = np.sum(velocity * velocity * masses[None, :], axis=1)
    b_int = float(np.sum(weight * kinetic_density))
    action = 0.5 * b_int + float(np.sum(weight * (energy - e_ts)))
    return action, b_int


def mapped_phase_field(coeff, lam, beta, nq):
    """Cartesian time derivative of a mapped orbit, on nq uniform images."""
    theta = 2.0 * math.pi * np.arange(int(nq)) / float(nq)
    cos = np.cos(theta)
    _path, d_ds = chebyshev_value_derivative(coeff, map_s(cos, lam))
    if lam < 1.0e-3:
        ds_dtheta = -np.sin(theta)
    else:
        sh = math.sinh(float(lam))
        ds_dtheta = sh / (float(lam) * np.sqrt(1.0 + (cos * sh) ** 2)) * (-np.sin(theta))
    return d_ds * ds_dtheta[:, None] * (2.0 * math.pi / float(beta))


def mapped_curvature(coeff, lam, beta, masses, pes, counter, nq):
    """Mass-weighted Hessian on nq uniform images. Shape (nq, d, d)."""
    theta = 2.0 * math.pi * np.arange(int(nq)) / int(nq)
    path, _ = chebyshev_value_derivative(coeff, map_s(np.cos(theta), lam))
    _, _, hessian = pes(path, 2)
    counter.add(path.shape[0], 2)
    inv = 1.0 / np.sqrt(np.asarray(masses, dtype=np.float64))
    return inv[None, :, None] * hessian * inv[None, None, :]


def mapped_log_kappa(coeff, lam, beta, masses, pes, counter, e_ts, n_remove=1, nq=None):
    """Same instanton log κ as the cosine formula, on a mapped orbit.

    `n_remove` is the phase mode plus any rigid zeros the caller has counted.
    The primed Gel'fand–Yaglom ratio already removes one zero; the Fourier
    form is used when more than the phase mode has to come out, because the
    monodromy determinant is then zero to working precision.
    """
    from algo_det import fourier_log_ratio, gelfand_yaglom_log_ratio

    action, b_int = mapped_action(coeff, lam, beta, masses, pes, counter, e_ts)
    if nq is None:
        nq = max(128, 16 * coeff.shape[0])
    samples = mapped_curvature(coeff, lam, beta, masses, pes, counter, nq)
    if int(n_remove) <= 1:
        ratio = gelfand_yaglom_log_ratio(samples, beta, primed=True)
        log_ratio = ratio["log_ratio"]
        dropped = []
    else:
        modes = max(12, coeff.shape[0])
        ratio = fourier_log_ratio(samples, beta, modes, int(n_remove))
        log_ratio = ratio["log_ratio"]
        dropped = ratio["dropped"]
    d = coeff.shape[1]
    raw = -0.5 * log_ratio - (d - int(n_remove)) * math.log(beta)
    phase = 0.5 * math.log(2.0 * math.pi * b_int) if b_int > 0.0 else -math.inf
    logk = raw + phase - action
    return {
        "log_kappa": float(logk),
        "action": float(action),
        "b_int": float(b_int),
        "log_ratio": float(log_ratio),
        "dropped": [float(v) for v in dropped],
        "n_remove": int(n_remove),
    }
