"""One instanton rate for a caller-supplied potential.

`rate(pes, saddle, minima, temperatures)` validates the stationary points,
scores harmonic TST with the Wigner and Bell factors and a uniform slice
above the crossover, and continues an index-1 cosine orbit below it. The
cosine count stops on the certified tail majorant. The kink-pair zero mode,
when the half-maximum separation is flat, is the tangent weight `J = √B / 2`.
Nothing here is an Eckart, H + H2, or H + CH4 formula.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from algo_det import (
    SymmetryKernelError,
    gelfand_yaglom_log_ratio,
    hill_assembly,
    log_kappa,
    molecule_log_kappa,
)
from algo_index import IndexLost
from algo_palc import refine_cosines, sweep_curve
from algo_krylov import (
    SaddlePreconditioner,
    _bordered_matvec,
    _jvp,
    eisenstat_walker,
    gmres,
    newton_krylov,
)
from cc_galerkin import (
    HALVING,
    StepRejected,
    dealias_M,
    galerkin_cc,
    orthonormal_span,
    projected_residual,
    rigid_generators_cc,
)
from separation import separation_quadrature, separation_quadrature_mass, tangent_jacobian

# Manuscript bar from hill.py (LN_KAPPA_TARGET, and half of it for the orbit).
# hill.py imports numba; the numbers are the bar, not a per-system knob.
LN_KAPPA_TARGET = 1.0e-7


def action_tolerance():
    return 0.5 * LN_KAPPA_TARGET
from spectral import (
    KB_DEFAULT,
    CallCounter,
    _eckart_basis,
    imaginary_mode,
    kinetic_integrals,
)
from tailbound import first_certified_count, optional_mapped_stop, tail_bound, truncation_allows_stop

AU_TIME_S = 2.4188843265857e-17
# Separation quadrature: the trapezoid and the linear rule must agree.
SEPARATION_FLAT = 1.0e-4


def dealias_m_three_halves(k_count):
    """Orszag 3/2 rule on the half-period cosine grid.

    A product of modes below `k_count` reaches wavenumber `2(k_count - 1)`.
    On the even extension that alias stays outside the retained band once
    `M >= ceil((3 k_count - 2) / 2)`.
    """
    if int(k_count) <= 1:
        return 2
    return max(2, (3 * int(k_count) - 1) // 2)


def sinh_theta(s, alpha):
    """Map uniform `s` in `[0, π]` to `θ` in `[0, π]`, clustered at `π/2`."""
    s = np.asarray(s, dtype=np.float64)
    if alpha <= 1.0e-8:
        return np.array(s, dtype=np.float64, copy=True)
    z = 2.0 * s / math.pi - 1.0
    t = np.sinh(alpha * z) / math.sinh(alpha)
    return 0.5 * math.pi * (t + 1.0)


def theta_prime(s, alpha):
    """`dθ/ds` for `sinh_theta`."""
    s = np.asarray(s, dtype=np.float64)
    if alpha <= 1.0e-8:
        return np.ones(s.shape, dtype=np.float64)
    z = 2.0 * s / math.pi - 1.0
    dt_dz = alpha * np.cosh(alpha * z) / math.sinh(alpha)
    return dt_dz


def s_of_theta(theta, alpha):
    """Inverse of `sinh_theta`."""
    theta = np.asarray(theta, dtype=np.float64)
    if alpha <= 1.0e-8:
        return np.array(theta, dtype=np.float64, copy=True)
    t = np.clip(2.0 * theta / math.pi - 1.0, -1.0 + 1.0e-15, 1.0 - 1.0e-15)
    z = np.arcsinh(t * math.sinh(alpha)) / alpha
    return 0.5 * math.pi * (z + 1.0)


def map_alpha(beta, omega):
    """Clustering that puts one curvature length on one radian of `s`.

    The core's half-width in the angle `θ = 2π τ / β` is `2π / (β ω)`.
    The identity map already has `dθ/ds = 1`, so a wider core stays uniform.
    Otherwise `α` solves `α / sinh α = min(1, that width)`.
    """
    if not (omega > 0.0 and beta > 0.0):
        return 0.0
    width = min(1.0, 2.0 * math.pi / (beta * omega))
    if width >= 1.0 - 1.0e-12:
        return 0.0
    lo, hi = 1.0e-6, 12.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        deriv = mid / math.sinh(mid)
        if deriv > width:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _full_weights(m):
    """Trapezoid on `[0, π]` doubled to the even extension on `[0, 2π]`."""
    w_half = np.full(m + 1, math.pi / m)
    w_half[0] *= 0.5
    w_half[-1] *= 0.5
    return 2.0 * w_half


def mapped_residual(coeff, beta, masses, pes, counter, alpha, m):
    """Galerkin residual of `m x'' = ∇V` in the sinh-mapped cosine basis.

    At `α = 0` the weights reduce to the uniform half-period rule.
    """
    coeff = np.asarray(coeff, dtype=np.float64)
    k_count, d = coeff.shape
    s = math.pi * np.arange(m + 1) / m
    w = _full_weights(m)
    th_p = theta_prime(s, alpha)
    tau_s = (beta / (2.0 * math.pi)) * th_p
    modes = np.arange(k_count)
    cos = np.cos(np.outer(s, modes))
    sin = np.sin(np.outer(s, modes))
    x = cos @ coeff
    _, gradient, _ = pes(x, 1)
    counter.add(x.shape[0], 1)
    xs = sin @ (-(modes[:, None]) * coeff)
    density = xs * masses[None, :] / tau_s[:, None]
    # η = cos(ks), η_s = −k sin(ks). The weak kinetic term is ∫ m x_s η_s / τ_s ds.
    kin = -((w[:, None] * sin) * modes[None, :]).T @ density
    force = (cos * (w * tau_s)[:, None]).T @ gradient
    return kin + force


def physical_samples(coeff, beta, alpha, n):
    """Uniform-`τ` images of a mapped cosine series. Shape `(n, dof)`."""
    tau = np.arange(n) * beta / n
    theta = 2.0 * math.pi * tau / beta
    # Half-period cosine: θ and 2π-θ share x, and θ lives in [0, π] after folding.
    theta = np.where(theta <= math.pi, theta, 2.0 * math.pi - theta)
    s = s_of_theta(theta, alpha)
    modes = np.arange(coeff.shape[0])
    return np.cos(np.outer(s, modes)) @ coeff


def _quadrature_action(coeff, beta, masses, pes, counter, alpha, v_ref, m):
    """Action from the barrier top, and `B = ∫ m ẋ² dτ`, on the mapped grid."""
    if alpha <= 1.0e-8:
        kinetic, b_int = kinetic_integrals(coeff, beta, masses)
        from cc_galerkin import potential_integral

        pot = potential_integral(coeff, beta, pes, counter, v_ref, m)
        return pot + kinetic, b_int
    s = math.pi * np.arange(m + 1) / m
    w = _full_weights(m)
    th_p = theta_prime(s, alpha)
    tau_s = (beta / (2.0 * math.pi)) * th_p
    modes = np.arange(coeff.shape[0])
    cos = np.cos(np.outer(s, modes))
    sin = np.sin(np.outer(s, modes))
    x = cos @ coeff
    energy, _, _ = pes(x, 0)
    counter.add(x.shape[0], 0)
    pot = float(np.sum(w * (energy - v_ref) * tau_s))
    xs = sin @ (-(modes[:, None]) * coeff)
    # (dx/dτ)² dτ = xs² / τ_s ds, and w integrates ds over the full period.
    integrand = np.sum(masses[None, :] * xs * xs, axis=1) / tau_s
    b_int = float(np.sum(w * integrand))
    return pot + 0.5 * b_int, b_int


def _shape_of(pes, x, mode, masses, minima, counter):
    """Curvature bound on the segment that joins the saddle to the minima.

    The instanton stays on that segment. Sampling out to infinity would follow
    a double-well Hessian that grows without bound and is not the orbit.
    `gap` is filled once a fluctuation spectrum exists.
    """
    x = np.asarray(x, dtype=np.float64)
    mode = np.asarray(mode, dtype=np.float64)
    coords = [0.0]
    for geo in minima:
        coords.append(float(np.dot(np.asarray(geo["x"], dtype=np.float64) - x, mode)))
    lo, hi = min(coords), max(coords)
    if hi - lo < 1.0e-8:
        lo, hi = -1.0, 1.0
    pad = 0.05 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 65)
    pts = x[None, :] + grid[:, None] * mode[None, :]
    _, _, hess = pes(pts, 2)
    counter.add(pts.shape[0], 2)
    radii = []
    for h in hess:
        sym = 0.5 * (h + h.T)
        radii.append(float(np.max(np.abs(np.linalg.eigvalsh(sym)))))
    lip = 0.0
    for i in range(len(grid) - 1):
        dist = abs(float(grid[i + 1] - grid[i]))
        if dist <= 0.0:
            continue
        diff = float(np.max(np.abs(hess[i + 1] - hess[i])))
        lip = max(lip, diff / dist)
    hess_bound = float(np.max(radii)) + 0.5 * lip * abs(float(grid[1] - grid[0]))
    _ = masses
    return {"hess": hess_bound, "hess_lip": lip, "gap": None, "length": float(hi - lo)}


def _fd_hessian(pes, x, counter):
    x = np.asarray(x, dtype=np.float64)
    scale = max(1.0, float(np.sqrt(np.mean(x * x))))
    step = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 3.0) * scale
    d = x.size
    plus = np.repeat(x[None, :], d, axis=0)
    minus = plus.copy()
    for i in range(d):
        plus[i, i] += step
        minus[i, i] -= step
    _, g_plus, _ = pes(plus, 1)
    _, g_minus, _ = pes(minus, 1)
    counter.add(2 * d, 1)
    hess = np.empty((d, d))
    for i in range(d):
        hess[:, i] = (g_plus[i] - g_minus[i]) / (2.0 * step)
    return 0.5 * (hess + hess.T)


def _as_batch_pes(pes):
    """Return `pes(x, deriv) -> energy, gradient, hessian` with `x` shaped `(n, d)`.

    A callable that already speaks that protocol is used as-is. A callable
    that returns `(energy, forces)` is treated as an rgpot-style force
    (gradient = −force) and its Hessian is a difference of forces. A missing
    Hessian at `deriv >= 2` is filled the same way.
    """

    def evaluate(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        out = pes(x, deriv)
        if out is None:
            raise TypeError("the potential returned nothing")
        if not isinstance(out, tuple):
            energy = np.asarray(out, dtype=np.float64)
            return energy, None, None
        energy = np.asarray(out[0], dtype=np.float64)
        gradient = None if len(out) < 2 or out[1] is None else np.asarray(out[1], dtype=np.float64)
        hessian = None if len(out) < 3 or out[2] is None else np.asarray(out[2], dtype=np.float64)
        if deriv >= 2 and hessian is None and gradient is not None:
            # The caller asked for a Hessian the potential does not carry.
            hessian = None
        return energy, gradient, hessian

    def wrapped(x, deriv):
        energy, gradient, hessian = evaluate(x, deriv)
        if deriv >= 1 and gradient is None:
            raise TypeError("the potential did not return a gradient")
        if deriv >= 2 and hessian is None:
            x = np.atleast_2d(np.asarray(x, dtype=np.float64))
            blocks = []
            counter = CallCounter()
            for row in x:
                blocks.append(_fd_hessian(wrapped_force, row, counter))
            hessian = np.stack(blocks, axis=0)
        return energy, gradient, hessian

    def wrapped_force(x, deriv):
        # Differences of the gradient already in hand. `deriv` 1 is enough.
        return evaluate(x, 1)

    return wrapped


def _project_spectrum(hess, masses, x):
    """Mass-weighted Hessian with translations and rotations removed.

    Returns eigenvalues, the external rank, and the Cartesian unstable mode
    when there is one.
    """
    hess = 0.5 * (np.asarray(hess, dtype=np.float64) + np.asarray(hess, dtype=np.float64).T)
    masses = np.asarray(masses, dtype=np.float64)
    d = hess.shape[0]
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * hess * inv[None, :]
    external = 0
    # Two or more atoms. A single Cartesian triple is not a rigid-body frame:
    # a collinear reduced coordinate also has length 3 and must be left intact.
    if d >= 6 and d % 3 == 0:
        q, _, _ = _eckart_basis(np.asarray(x, dtype=np.float64), masses)
        external = int(q.shape[1])
        if external:
            projector = np.eye(d) - q @ q.T
            hw = projector @ hw @ projector
    hw = 0.5 * (hw + hw.T)
    ev = np.linalg.eigvalsh(hw)
    return ev, external, hw


def _inertia(ev, external):
    ev = np.asarray(ev, dtype=np.float64)
    order = np.argsort(np.abs(ev))
    kept = np.delete(ev, order[:external]) if external else ev
    if kept.size == 0:
        return 0, 0, kept
    scale = float(np.max(np.abs(kept))) if kept.size else 0.0
    # A finite-difference Hessian leaves a rigid zero a few parts in 1e5 below
    # the largest curvature. The threshold tracks that curvature, so a wide,
    # soft barrier is not flattened into the floor.
    floor = 1.0e-5 * scale
    n_neg = int(np.sum(kept < -floor))
    n_zero = int(np.sum(np.abs(kept) <= floor))
    return n_neg, n_zero, kept


def _geometry(raw, pes, masses_default):
    x = np.asarray(raw["x"], dtype=np.float64).reshape(-1)
    stored_hessian = raw.get("hessian")
    stored_energy = raw.get("energy")
    # A supplied Hessian is the one the caller holds. Asking the surface for
    # another builds a finite-difference matrix and then discards it.
    if stored_hessian is not None:
        hessian = np.asarray(stored_hessian, dtype=np.float64)
        if stored_energy is not None:
            energy = np.array([float(stored_energy)])
            _, gradient, _ = pes(x[None, :], 1)
        else:
            energy, gradient, _ = pes(x[None, :], 1)
    else:
        energy, gradient, hessian = pes(x[None, :], 2)
        if stored_energy is not None:
            energy = np.array([float(stored_energy)])
    masses = raw.get("masses", masses_default)
    masses = np.asarray(masses if masses is not None else np.ones(x.size), dtype=np.float64)
    return {
        "x": x,
        "energy": float(np.asarray(energy).reshape(-1)[0]),
        "gradient": None if gradient is None else np.asarray(gradient, dtype=np.float64).reshape(-1),
        "hessian": np.asarray(hessian, dtype=np.float64).reshape(x.size, x.size),
        "masses": masses,
    }


def validate(pes, saddle, minima):
    """Eckart-project rigid modes and require a saddle of index 1, minima of index 0."""
    if not minima:
        raise ValueError("at least one reactant minimum is required")
    saddle_g = _geometry(saddle, pes, None)
    masses = saddle_g["masses"]
    minimum_g = []
    for item in minima:
        geo = _geometry(item, pes, masses)
        if geo["masses"].shape != masses.shape:
            geo["masses"] = masses
        minimum_g.append(geo)
    spec, external, _ = _project_spectrum(saddle_g["hessian"], masses, saddle_g["x"])
    n_neg, n_zero, kept = _inertia(spec, external)
    if n_neg != 1:
        raise ValueError(
            f"saddle Hessian has index {n_neg} after removing {external} rigid modes"
            f" ({n_zero} modes inside the roundoff floor)"
        )
    for i, geo in enumerate(minimum_g):
        ev, ext, _ = _project_spectrum(geo["hessian"], masses, geo["x"])
        neg, zero, _ = _inertia(ev, ext)
        if neg != 0:
            raise ValueError(
                f"minimum {i} has index {neg} after removing {ext} rigid modes"
            )
        geo["n_external"] = ext
        geo["n_zero"] = zero
    mode, curvature = imaginary_mode(saddle_g["hessian"], masses)
    omega = math.sqrt(-curvature)
    return {
        "saddle": saddle_g,
        "minima": minimum_g,
        "masses": masses,
        "mode": mode,
        "omega": omega,
        "curvature": curvature,
        "n_external": external,
        "kept": kept,
    }


def _frequencies(ev, external):
    _, _, kept = _inertia(ev, external)
    positive = kept[kept > 0.0]
    negative = kept[kept < 0.0]
    return np.sqrt(positive), np.sqrt(np.abs(negative))


def _log_sinh_q(omegas, beta):
    total = 0.0
    for w in omegas:
        total += -math.log(2.0 * math.sinh(0.5 * beta * float(w)))
    return total


def _classical_log_k(beta, barrier, omega_r, omega_ts):
    if omega_r.size == 0:
        return -math.log(2.0 * math.pi * beta) - beta * barrier
    log_pref = -math.log(2.0 * math.pi) + float(np.sum(np.log(omega_r)))
    if omega_ts.size:
        log_pref -= float(np.sum(np.log(omega_ts)))
    return log_pref - beta * barrier


def _quantum_log_k(beta, barrier, omega_r, omega_ts):
    if omega_r.size == 0:
        return None
    return (
        -math.log(2.0 * math.pi * beta)
        + _log_sinh_q(omega_ts, beta)
        - _log_sinh_q(omega_r, beta)
        - beta * barrier
    )


def _parabolic_transmission(energy, v_top, omega):
    """Exact transmission of a parabolic barrier of frequency `omega`.

    `P = 1 / (1 + exp(2π (V - E) / ω))`. The reactant energy cuts the
    integral; the Taylor threshold of the real barrier is not used.
    """
    expo = (2.0 * math.pi / omega) * (v_top - energy)
    if expo > 60.0:
        return math.exp(-expo)
    if expo < -60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(expo))


def _uniform_kappa(omega, barrier, beta):
    """Thermal parabolic transmission from the reactant energy up.

    `κ = ∫ P(E) exp(-β(E-V)) β dE`. `P` is the parabolic barrier fixed by
    `ω`. The reactant cuts the unbounded tail that makes Bell's factor
    diverge at the crossover. Doubling the grid is the uncertainty. This is
    not the barrier-top Taylor series.
    """
    v_drop = max(barrier, 0.0)
    lo = -beta * v_drop
    hi = 40.0

    def log_integrand(x):
        energy_drop = -x / beta
        prob = _parabolic_transmission(0.0, energy_drop, omega)
        if prob <= 0.0:
            return -math.inf
        return math.log(prob) - x

    def integrate(n, lo_limit):
        xs = np.linspace(lo_limit, hi, n + 1)
        logs = [log_integrand(float(x)) for x in xs]
        acc = 0.0
        for i in range(n):
            a, b = logs[i], logs[i + 1]
            width = float(xs[i + 1] - xs[i])
            if a == -math.inf and b == -math.inf:
                continue
            top = a if a > b else b
            acc += width * math.exp(top) * 0.5 * (
                (0.0 if a == -math.inf else math.exp(a - top))
                + (0.0 if b == -math.inf else math.exp(b - top))
            )
        return acc

    if log_integrand(lo) < -40.0:
        left, right = lo, 0.0
        for _ in range(50):
            mid = 0.5 * (left + right)
            if log_integrand(mid) < -40.0:
                left = mid
            else:
                right = mid
        lo = left
    coarse = integrate(80, lo)
    fine = integrate(160, lo)
    if coarse <= 0.0 or fine <= 0.0:
        raise ValueError("the uniform integral vanished")
    unc = abs(math.log(fine) - math.log(coarse))
    if unc > 1.0e-3:
        finer = integrate(320, lo)
        return finer, abs(math.log(finer) - math.log(fine))
    return fine, unc


def _bell_wigner(beta, omega):
    u = beta * omega
    wigner = 1.0 + (u * u) / 24.0
    turn = 2.0 * math.pi
    if u < turn * (1.0 - 1.0e-8):
        bell = (0.5 * u) / math.sin(0.5 * u)
    else:
        bell = math.inf
    return wigner, bell


def _generators(coeff, beta, masses, nodes, alpha):
    if alpha <= 1.0e-8:
        return rigid_generators_cc(coeff, beta, masses, nodes)
    d = coeff.shape[1]
    if d < 6 or d % 3 != 0:
        return np.zeros((coeff.size, 0))
    q, _, _ = _eckart_basis(coeff[0], masses)
    if q.shape[1] == 0:
        return np.zeros((coeff.size, 0))
    cols = []
    for j in range(q.shape[1]):
        g = np.zeros_like(coeff)
        g[0] = q[:, j] / np.sqrt(masses)
        cols.append(g.reshape(-1))
    return orthonormal_span(np.column_stack(cols))


def _residual_of(coeff, beta, masses, pes, counter, alpha, nodes):
    if alpha <= 1.0e-8:
        residual, _, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, False, nodes)
        return residual
    return mapped_residual(coeff, beta, masses, pes, counter, alpha, nodes)


def _projected_norm(residual, generators, masses):
    return projected_residual(residual, generators, masses)[1]


def orbit_index(coeff, beta, masses, pes, counter, nodes, alpha):
    """Negative eigenvalues of the action Hessian on the rigid-mode complement."""
    n = coeff.size
    if n > 480:
        # A dense spectrum is larger than the Matsubara blocks we factor.
        # The sign of the curvature along the first cosine is the index then.
        mode = np.zeros_like(coeff)
        mode[1] = coeff[1]
        scale = np.linalg.norm(mode)
        if scale == 0.0:
            return 0, 0
        base = _residual_of(coeff, beta, masses, pes, counter, alpha, nodes)
        step = 1.0e-6
        moved = _residual_of(coeff + step * mode / scale, beta, masses, pes, counter, alpha, nodes)
        ray = float(np.sum(mode / scale * (moved - base) / step))
        return (1, 0) if ray < 0.0 else (0, 0)
    if alpha <= 1.0e-8:
        _, jac, _, _ = galerkin_cc(coeff, beta, masses, pes, counter, True, nodes)
    else:
        # One column of the Jacobian per coefficient, from the residual.
        flat = coeff.reshape(-1)
        jac = np.empty((flat.size, flat.size))
        base = _residual_of(coeff, beta, masses, pes, counter, alpha, nodes).reshape(-1)
        step = 1.0e-6 * (1.0 + np.linalg.norm(coeff))
        for i in range(flat.size):
            flat[i] += step
            moved = _residual_of(coeff, beta, masses, pes, counter, alpha, nodes).reshape(-1)
            jac[:, i] = (moved - base) / step
            flat[i] -= step
    generators = _generators(coeff, beta, masses, nodes, alpha)
    sym = 0.5 * (jac + jac.T)
    if generators.shape[1]:
        projector = np.eye(n) - generators @ generators.T
        sym = projector @ sym @ projector
    ev = np.linalg.eigvalsh(sym)
    scale = max(1.0, float(np.max(np.abs(ev))))
    floor = 1.0e-8 * scale
    n_neg = int(np.sum(ev < -floor))
    n_zero = int(np.sum(np.abs(ev) <= floor))
    return n_neg, n_zero


def _bracket(x_ts, mode, masses, beta, pes, counter, alpha, tol):
    nodes = dealias_m_three_halves(2)
    coeff0 = np.zeros((2, x_ts.size))
    coeff0[0] = x_ts
    nu = 2.0 * math.pi / beta
    # Curvature of the quadratic action along the unstable cosine.
    # Recomputed from a residual difference so the map is included.
    def slope(amp):
        coeff = coeff0.copy()
        coeff[1] = amp * mode
        residual = _residual_of(coeff, beta, masses, pes, counter, alpha, nodes)
        return float(residual[1] @ mode)

    lo = math.sqrt(max(tol, 1.0e-12))
    # Walk until the residual along the mode changes sign.
    if slope(lo) > 0.0:
        lo *= 0.5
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
    _ = nu
    return 0.5 * (lo + hi)


def _newton(coeff, beta, masses, pes, counter, tol, hessian, alpha):
    nodes = dealias_m_three_halves(coeff.shape[0])
    if alpha <= 1.0e-8:
        coeff, history, norm = newton_krylov(
            coeff, beta, masses, pes, counter, tol, hessian, nodes)
        return coeff, norm, history
    coeff = np.array(coeff, dtype=np.float64, copy=True)
    residual = _residual_of(coeff, beta, masses, pes, counter, alpha, nodes)
    generators = _generators(coeff, beta, masses, nodes, alpha)
    _, norm = projected_residual(residual, generators, masses)
    eta = 0.5
    previous = None
    history = []
    for _ in range(20):
        if norm < tol:
            break
        eta = eisenstat_walker(eta, norm, previous)
        precondition = SaddlePreconditioner(hessian, masses, beta, coeff.shape[0], generators)
        size = coeff.size + generators.shape[1]
        rhs = np.zeros(size)
        rhs[: coeff.size] = -residual.reshape(-1)

        def apply(vector, residual=residual, generators=generators, coeff=coeff, nodes=nodes):
            if alpha <= 1.0e-8:
                return _bordered_matvec(
                    vector, coeff, residual, generators, beta, masses, pes, counter, nodes)
            n = coeff.size
            nr = generators.shape[1]
            direction = vector[:n].reshape(coeff.shape)
            scale = np.linalg.norm(direction)
            if scale == 0.0:
                product = np.zeros_like(residual)
            else:
                step = math.sqrt(np.finfo(np.float64).eps) * (1.0 + np.linalg.norm(coeff)) / scale
                moved = _residual_of(
                    coeff + step * direction, beta, masses, pes, counter, alpha, nodes)
                product = (moved - residual) / step
            out = np.empty(n + nr)
            out[:n] = product.reshape(-1)
            if nr:
                out[:n] = out[:n] + generators @ vector[n:]
                out[n:] = generators.T @ vector[:n]
            return out

        step, _, _ = gmres(apply, rhs, precondition, eta)
        step = step[: coeff.size]
        if generators.shape[1]:
            step = step - generators @ (generators.T @ step)
        length = 1.0
        accepted = False
        _, kinetic_now = _quadrature_action(coeff, beta, masses, pes, counter, alpha, 0.0, nodes)
        for _half in range(8):
            trial = coeff + (length * step).reshape(coeff.shape)
            trial_res = _residual_of(trial, beta, masses, pes, counter, alpha, nodes)
            _, trial_norm = projected_residual(trial_res, generators, masses)
            _, kinetic_trial = _quadrature_action(
                trial, beta, masses, pes, counter, alpha, 0.0, nodes)
            ratio = kinetic_trial / kinetic_now if kinetic_now > 0.0 else 1.0
            if trial_norm < norm and ratio >= HALVING ** 2:
                coeff = trial
                residual = trial_res
                accepted = True
                norm = trial_norm
                break
            length *= HALVING
        history.append({"accepted": accepted, "residual": float(norm), "forcing": float(eta)})
        if not accepted:
            raise StepRejected(
                f"mapped Newton rejected at residual {norm:.3e} with {coeff.shape[0]} cosines")
        if len(history) >= 6 and history[-1]["residual"] > 0.1 * history[0]["residual"]:
            raise StepRejected(
                f"mapped Newton is not contracting at residual {norm:.3e}"
            )
        previous = norm
        generators = _generators(coeff, beta, masses, nodes, alpha)
    else:
        if norm >= tol:
            raise StepRejected(
                f"mapped Newton stopped at residual {norm:.3e} with {coeff.shape[0]} cosines")
    return coeff, float(norm), history


def _matsubara_cap(beta, hess_bound, mass_min):
    """Cosines through several curvature times, then the tail majorant takes over.

    `j0` is the Matsubara index where the free frequency meets `√(|V''|/m)`,
    the same index the log-determinant bound charges to the gap. The envelope
    that certifies the stop reads a short window of modes, so the ladder
    extends a fixed number of those windows past `j0` and no further.
    """
    curv = abs(hess_bound) / max(mass_min, 1.0e-30)
    j0 = max(1, int(math.ceil(beta * math.sqrt(max(curv, 0.0)) / (2.0 * math.pi))))
    return max(16, min(4096, j0 * 32))


def _grow(x_ts, mode, masses, beta, pes, counter, hessian, alpha, shape, tol, tail_tol):
    """Newton–Krylov, doubling cosines until the certified tail allows the stop."""
    amp = _bracket(x_ts, mode, masses, beta, pes, counter, alpha, tol)
    cap = _matsubara_cap(beta, shape["hess"], float(np.min(masses)))
    bound = None
    norm = None
    certified = False
    k_count = 4
    coeff = None
    while True:
        start = np.zeros((k_count, x_ts.size))
        start[0] = x_ts
        start[1] = amp * mode
        if coeff is not None and coeff.shape[0] <= k_count:
            start[: coeff.shape[0]] = coeff
        try:
            coeff, norm, _ = _newton(start, beta, masses, pes, counter, tol, hessian, alpha)
        except StepRejected:
            # A coarse cosine space can sit outside the Newton basin.
            # Doubling is the resolution ladder, not a new tolerance.
            if k_count >= cap:
                raise
            k_count = min(cap, k_count * 2)
            coeff = None
            continue
        n_neg, n_zero = orbit_index(
            coeff, beta, masses, pes, counter, dealias_m_three_halves(coeff.shape[0]), alpha)
        if n_neg == 0:
            raise StepRejected(
                f"the orbit fell to index 0 at {coeff.shape[0]} cosines"
                f" ({n_zero} modes on the roundoff floor)"
            )
        if n_neg != 1:
            raise StepRejected(
                f"the orbit index is {n_neg}, not 1, at {coeff.shape[0]} cosines"
            )
        # No spectral gap yet: one index-1 orbit is enough to measure it.
        # Doubling before that walks up to the floating-point cap.
        if not shape["gap"]:
            break
        shape_tuple = (shape["hess"], shape["hess_lip"], shape["gap"])
        bound = tail_bound(coeff, beta, masses, shape_tuple)
        if truncation_allows_stop(bound, tail_tol):
            certified = True
            break
        if coeff.shape[0] >= cap:
            break
        k_count = min(cap, coeff.shape[0] * 2)
        grown = np.zeros((k_count, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff = grown
    return coeff, {
        "residual": float(norm),
        "amplitude": float(amp),
        "bound": bound,
        "certified": certified,
        "cosines": int(coeff.shape[0]),
        "index": 1,
    }


def _kernel_failure(exc):
    return {
        "log_kappa": None,
        "action": None,
        "b_int": None,
        "jacobian": None,
        "phase": None,
        "separation": None,
        "flat_pair": False,
        "bound": None,
        "logdet_route": "hill",
        "beads": 0,
        "fluctuation": {"dropped": list(exc.dropped)},
        "kernel_error": str(exc),
    }


def _score(coeff, beta, masses, pes, counter, v_barrier, alpha, shape, x_ts=None, h_ts=None):
    nodes = dealias_m_three_halves(coeff.shape[0])
    action, b_int = _quadrature_action(coeff, beta, masses, pes, counter, alpha, v_barrier, nodes)
    n_sample = max(64, 2 * nodes)
    images = physical_samples(coeff, beta, alpha, n_sample)
    _, _, hess = pes(images, 2)
    counter.add(images.shape[0], 2)
    inv = 1.0 / np.sqrt(masses)
    samples = inv[None, :, None] * hess * inv[None, None, :]
    try:
        gy = gelfand_yaglom_log_ratio(samples, beta, primed=True)
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ValueError):
        # A cold kink can overflow the monodromy. The Hill determinant is the
        # score in more than one coordinate, so that failure is not the rate.
        gy = {"log_ratio": float("nan")}
    d = coeff.shape[1]
    # Route: a constant curvature uses the block-circulant symbol. The
    # crossover in the structured factor is an operation count, `P n = 400`.
    variation = float(np.max(np.std(samples.reshape(n_sample, -1), axis=0)))
    scale = float(np.max(np.abs(samples))) + 1.0
    if variation < 1.0e-8 * scale and n_sample * d >= 400:
        route = "circulant"
    elif d * (2 * coeff.shape[0] + 1) >= 400:
        route = "gelfand-yaglom"
    else:
        route = "dense"
    raw = -0.5 * gy["log_ratio"] - (d - 1) * math.log(beta)
    phase = 0.5 * math.log(max(2.0 * math.pi * b_int, 1.0e-300))
    single = raw + phase - action
    # A molecule's primed ratio still has to be divided by the saddle
    # vibrations and the rotational inertia. The one-dimensional check at
    # α = 0 is the monodromy, which is the reference only when that division
    # is empty.
    molecule = d >= 6 and d % 3 == 0 and x_ts is not None and h_ts is not None
    reference = {}
    if molecule and alpha <= 1.0e-8:
        try:
            reference = molecule_log_kappa(
                coeff, beta, masses, pes, counter, v_barrier, x_ts, h_ts,
                nq=max(n_sample, 512))
        except SymmetryKernelError as exc:
            return _kernel_failure(exc)
        single = float(reference["log_kappa"])
        action = float(reference["action"])
        b_int = float(reference["b_int"])
        phase = float(reference["phase"])
        route = "hill"
    elif alpha <= 1.0e-8 and d > 1 and h_ts is not None:
        try:
            reference = hill_assembly(coeff, beta, masses, pes, counter, v_barrier, h_ts, n_external=0)
        except SymmetryKernelError as exc:
            return _kernel_failure(exc)
        single = float(reference["log_kappa"])
        action = float(reference["action"])
        b_int = float(reference["b_int"])
        phase = float(reference["phase"])
        route = "hill"
    elif alpha <= 1.0e-8:
        reference = log_kappa(coeff, beta, masses, pes, counter, v_barrier, nq=n_sample)
        single = float(reference["log_kappa"])
        action = float(reference["action"])
        b_int = float(reference["b_int"])
        phase = 0.5 * math.log(max(2.0 * math.pi * b_int, 1.0e-300))
    # Bead images for the tangent Jacobian. The count resolves the cosine
    # content: four beads per resolved mode, rounded up to a power of two.
    n_beads = 1 << max(5, int(math.ceil(math.log2(max(8 * coeff.shape[0], 32)))))
    beads = physical_samples(coeff, beta, alpha, n_beads).reshape(-1)
    j_tangent = tangent_jacobian(beads, n_beads, d, beta)

    def action_of(path, beads=beads, beta=beta, n_beads=n_beads, d=d):
        path = np.asarray(path, dtype=np.float64).reshape(n_beads, d)
        beta_n = beta / n_beads
        energy, _, _ = pes(path, 0)
        pot = beta_n * float(np.sum(energy - v_barrier))
        kin = 0.0
        for i in range(n_beads):
            dq = path[(i + 1) % n_beads] - path[i]
            kin += float(np.sum(masses * dq * dq))
        return pot + 0.5 * kin / beta_n

    # The separation integral calls the action many times. Skip it when the
    # orbit has not developed two cores: one speed peak means a single zero mode
    # and the bead-norm phase already in `single`.
    from separation import _speeds, _two_peaks

    speed = _speeds(beads, n_beads, d, beta)
    peaks = _two_peaks(speed)
    gap = abs(int(peaks[1]) - int(peaks[0]))
    gap = min(gap, n_beads - gap)
    separated = gap > n_beads // 16
    weight = None
    lam2, lam3 = _soft_gaps(samples, beta)
    flat_pair = False
    if separated:
        weight = separation_quadrature(beads, n_beads, d, beta, 8, action_of)
        # A kink pair has a second eigenvalue at the kernel, not merely a
        # quiet separation integral. The ratio to the next eigenvalue is the
        # gap test; 1e-4 is the same two-rule tolerance as the quadrature.
        flat_pair = (
            weight["domain_tail"] <= SEPARATION_FLAT
            and weight["end_panel"] <= SEPARATION_FLAT
            and abs(lam2) <= SEPARATION_FLAT * max(abs(lam3), 1.0e-30)
        )
    if flat_pair:
        # Opposite velocities on the two peaks and a bead-scale eigenvalue are
        # the kink–antikink separation. The collective coordinate replaces the
        # Gaussian. The mode is not omitted as a symmetry. Any other flat pair
        # keeps the previous weight.
        from separation import is_separation_mode, peak_velocity_signs, separation_log_factor

        signs = peak_velocity_signs(beads, n_beads, d, peaks)
        dropped = (reference.get("dropped") or []) if reference else []
        in_product = not any(
            abs(abs(float(value)) - abs(lam2)) <= 0.05 * max(abs(lam2), 1.0e-30) for value in dropped
        )
        if is_separation_mode(lam2, n_beads, signs):
            # The 1/nq² law and the opposite-sign overlap are both required.
            # Size alone does not select this mode. The integral runs once
            # over [sigma_lo, β/2], with J = √(B/2), and the flat dwell
            # contributes exp(−β E_flat) inside the action.
            from separation import dwell_jacobian

            gaussian = 0.5 * math.log(max(abs(lam2), 1.0e-300)) if in_product else 0.0
            energy, _, _ = pes(beads.reshape(n_beads, d), 0)
            slow = speed <= 0.2 * max(float(np.max(speed)), 1.0e-30)
            if np.any(slow):
                e_flat = float(np.median(energy[slow] - v_barrier))
            else:
                e_flat = 0.0
            once = separation_quadrature(
                beads, n_beads, d, beta, 8, action_of, masses, half_period=True)
            collective = float(once["collective"]) - beta * e_flat
            logk = single - phase + gaussian + collective
        else:
            logk = single - phase + 0.5 * math.log(max(abs(lam2), 1.0e-300)) + weight["weight"]
        jacobian = weight["jacobian"]
    else:
        logk = single
        jacobian = j_tangent
    shape_tuple = (shape["hess"], shape["hess_lip"], shape["gap"] or 0.0)
    bound = tail_bound(coeff, beta, masses, shape_tuple) if shape["gap"] else None
    return {
        "log_kappa": float(logk),
        "action": float(action),
        "b_int": float(b_int),
        "jacobian": float(jacobian),
        "phase": float(phase),
        "separation": weight,
        "flat_pair": bool(flat_pair),
        "bound": bound,
        "logdet_route": route,
        "beads": int(n_beads),
        "fluctuation": reference if route == "hill" else None,
    }


def _soft_gaps(samples, beta):
    """Two smallest absolute eigenvalues above the kernel, from the low Matsubara blocks."""
    mean = np.mean(samples, axis=0)
    d = mean.shape[0]
    nu = 2.0 * math.pi / beta
    blocks = [mean + ((nu * k) ** 2) * np.eye(d) for k in range(0, 4)]
    ev = np.concatenate([np.linalg.eigvalsh(0.5 * (b + b.T)) for b in blocks])
    order = np.sort(np.abs(ev))
    if order.size < 3:
        pad = float(order[-1]) if order.size else 1.0
        while order.size < 3:
            order = np.append(order, pad)
    return float(order[1]), float(order[2])


def _continue(coeff, beta, beta_target, masses, pes, counter, hessian, alpha, shape, tol, tail_tol):
    """Index-preserving continuation in β. A step that leaves index 1 is halved."""
    steps = 0
    info = {"residual": None, "certified": False, "bound": None, "cosines": coeff.shape[0]}
    while beta < beta_target * (1.0 - 1.0e-12):
        factor = min(1.25, beta_target / beta)
        accepted = False
        for _ in range(8):
            trial_beta = beta * factor
            try:
                trial, info = _grow_from(
                    coeff, trial_beta, masses, pes, counter, hessian, alpha, shape, tol, tail_tol)
            except (StepRejected, RuntimeError):
                factor = 1.0 + 0.5 * (factor - 1.0)
                if factor < 1.01:
                    raise RuntimeError(f"continuation stalled at beta {beta:.6e}") from None
                continue
            coeff, beta = trial, trial_beta
            steps += 1
            accepted = True
            break
        if not accepted:
            raise RuntimeError(f"continuation stalled at beta {beta:.6e}")
    info["steps"] = steps
    return coeff, beta, info


def _grow_from(coeff, beta, masses, pes, counter, hessian, alpha, shape, tol, tail_tol):
    """Re-solve a warm-started orbit and let the certified tail add cosines."""
    nodes_k = coeff.shape[0]
    coeff, norm, _ = _newton(coeff, beta, masses, pes, counter, tol, hessian, alpha)
    n_neg, n_zero = orbit_index(
        coeff, beta, masses, pes, counter, dealias_m_three_halves(coeff.shape[0]), alpha)
    if n_neg != 1:
        raise StepRejected(
            f"continuation left index 1 for index {n_neg}"
            f" ({n_zero} floor modes, started from {nodes_k} cosines)"
        )
    cap = _matsubara_cap(beta, shape["hess"], float(np.min(masses)))
    bound = None
    certified = False
    previous_tail = None
    while True:
        if shape["gap"]:
            bound = tail_bound(coeff, beta, masses, (shape["hess"], shape["hess_lip"], shape["gap"]))
            if truncation_allows_stop(bound, tail_tol):
                certified = True
                break
            if coeff.shape[0] >= cap:
                break
            # Two doublings that do not tighten a stable majorant will not
            # certify by walking up to the floating-point cap.
            if (
                previous_tail is not None
                and previous_tail["stable"]
                and bound["stable"]
                and bound["ln_kappa"] >= 0.99 * previous_tail["ln_kappa"]
            ):
                break
            if not bound["stable"] and coeff.shape[0] >= 128:
                break
            previous_tail = bound
        else:
            break
        grown = np.zeros((min(cap, max(coeff.shape[0] * 2, coeff.shape[0] + 2)), coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff, norm, _ = _newton(grown, beta, masses, pes, counter, tol, hessian, alpha)
        n_neg, _ = orbit_index(
            coeff, beta, masses, pes, counter, dealias_m_three_halves(coeff.shape[0]), alpha)
        if n_neg != 1:
            raise StepRejected(f"added cosines left the orbit at index {n_neg}")
    return coeff, {
        "residual": float(norm),
        "certified": certified,
        "bound": bound,
        "cosines": int(coeff.shape[0]),
    }


def _fill_gap(coeff, beta, masses, pes, counter, alpha, shape):
    if shape["gap"]:
        return
    n = max(64, 2 * dealias_m_three_halves(coeff.shape[0]))
    images = physical_samples(coeff, beta, alpha, n)
    _, _, hess = pes(images, 2)
    counter.add(images.shape[0], 2)
    inv = 1.0 / np.sqrt(masses)
    samples = inv[None, :, None] * hess * inv[None, None, :]
    gap = _soft_gaps(samples, beta)[0]
    # A gap that is only a roundoff zero is not a spectral gap.
    if gap > 0.0:
        shape["gap"] = 0.5 * gap


def _point(temperature, beta, regime, log_kappa, uncertainty, log_k, parameters, error=None, calls=None):
    row = {
        "temperature_K": float(temperature),
        "beta": float(beta),
        "regime": regime,
        "log_kappa": None if log_kappa is None else float(log_kappa),
        "kappa": None,
        "log_k": None if log_k is None else float(log_k),
        "k_per_s": None,
        "uncertainty": None if uncertainty is None else float(uncertainty),
        "parameters": parameters,
        "error": error,
        "calls": None if calls is None else {key: int(value) for key, value in calls.items()},
    }
    if log_kappa is not None and math.isfinite(log_kappa):
        row["kappa"] = float(math.exp(log_kappa)) if log_kappa < 700.0 else math.inf
    if log_k is not None and math.isfinite(log_k):
        log_k_s = log_k - math.log(AU_TIME_S)
        row["k_per_s"] = float(math.exp(log_k_s)) if log_k_s < 700.0 else math.inf
    return row


def _bead_separation(coeff, beta, masses, pes, saddle_energy, h_ts):
    """Bead bulk plus the mass-metric separation weight.

    This is the Müller–Brown column: the ring fluctuation with the two soft
    eigenvalues restored as the tangent weight `J = √B/2`. Systems larger
    than a few hundred modes skip the dense bead matrix and return nothing.
    """
    d = int(masses.shape[0]) if hasattr(masses, "shape") else len(masses)
    n_lo = 96 if d <= 6 else 16
    n_hi = n_lo * 2
    if n_hi * d > 400:
        return None
    masses = np.asarray(masses, dtype=np.float64)

    def path(n):
        return physical_samples(coeff, beta, 0.0, n)

    def bulk(q):
        n = q.shape[0]
        dt = beta / n
        spring = 1.0 / dt ** 2
        _, _, hess = pes(q, 2)
        nd = n * d
        dyn = np.zeros((nd, nd))
        bn = 0.0
        for j in range(n):
            nxt = (j + 1) % n
            sl = slice(j * d, (j + 1) * d)
            inv = 1.0 / np.sqrt(masses)
            hw = inv[:, None] * hess[j] * inv[None, :]
            dyn[sl, sl] += hw
            for a in range(d):
                ia = j * d + a
                dyn[ia, ia] += 2.0 * spring
                ib = nxt * d + a
                dyn[ia, ib] -= spring
                dyn[ib, ia] -= spring
                dq = q[nxt, a] - q[j, a]
                bn += masses[a] * dq * dq
        ev = np.linalg.eigvalsh(0.5 * (dyn + dyn.T))
        order = np.argsort(np.abs(ev))
        full = float(np.sum(np.log(np.maximum(np.abs(ev), 1e-300))))
        l1 = max(abs(ev[order[0]]), 1e-300)
        l2 = max(abs(ev[order[1]]), 1e-300)
        raw = math.log(n) - (nd - 1) * math.log(dt) - 0.5 * full + 0.5 * math.log(l1) + 0.5 * math.log(l2)
        phase = 0.5 * math.log(2.0 * math.pi * bn / dt)
        energy, _, _ = pes(q, 0)
        action = float(np.sum(energy - saddle_energy)) * dt + 0.5 * bn / dt
        extra = 0.0
        if h_ts is not None:
            inv = 1.0 / np.sqrt(masses)
            hw = inv[:, None] * np.asarray(h_ts, dtype=np.float64) * inv[None, :]
            for lam in np.linalg.eigvalsh(0.5 * (hw + hw.T)):
                if lam > 0.0:
                    extra += math.log(2.0 * math.sinh(0.5 * beta * math.sqrt(lam)))
        return raw + phase + extra - action

    q_hi = path(n_hi)
    q_lo = path(n_lo)

    def action_of(flat, n=n_hi):
        q = np.asarray(flat, dtype=np.float64).reshape(n, d)
        beta_n = beta / n
        energy, _, _ = pes(q, 0)
        pot = beta_n * float(np.sum(energy - saddle_energy))
        kin = 0.0
        for i in range(n):
            dq = q[(i + 1) % n] - q[i]
            kin += float(np.dot(masses, dq * dq))
        return pot + 0.5 * kin / beta_n

    weight = separation_quadrature_mass(q_hi.reshape(-1), n_hi, d, beta, masses, 6, action_of)
    bulk_hi = bulk(q_hi)
    bulk_lo = bulk(q_lo)
    return {
        "bulk": float(bulk_hi),
        "bulk_err": abs(float(bulk_hi - bulk_lo)),
        "weight": float(weight["weight"]),
        "log_kappa": float(bulk_hi + weight["weight"]),
        "end_panel": float(weight["end_panel"]),
    }


def _degenerate_pair(lowest):
    """A near-equal pair sitting well above one deeper negative eigenvalue.

    That pair is the symmetry-breaking pitchfork: the index leaves 1 by two
    when the step crosses it. Numerical kernel zeros are not the pair. A
    floor of 1e-12 glued those zeros together and called every linear
    molecule's phase mode a pitchfork.
    """
    vals = [float(v) for v in lowest]
    if len(vals) < 3:
        return False
    deep = min(vals)
    if deep >= 0.0:
        return False
    kernel = 1.0e-6 * max(abs(deep), 1.0e-8)
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if abs(vals[i]) <= kernel or abs(vals[j]) <= kernel:
                continue
            scale = max(abs(vals[i]), abs(vals[j]))
            close = abs(vals[i] - vals[j]) <= 0.05 * scale
            shallow = abs(vals[i]) < 0.05 * abs(deep)
            if close and shallow:
                return True
    return False


def _beyond_crossover_multiple(beta, beta_c, multiple):
    """Whether `beta / beta_c` exceeds the integer `multiple`, on the doubles.

    The doubles are compared as rationals, so the quotient is never rounded
    before it meets the bound. `beta_c` is 2 pi over a Hessian eigenfrequency
    and carries that rounding, so a temperature that is an exact multiple of
    the crossover in the input can sit one ulp on either side. Which side it
    sits on only picks the route and not the answer: a rejected continuation
    does not discard an orbit that another route converged.
    """
    return Fraction(beta) > int(multiple) * Fraction(beta_c)


def _earlier_march(march_failure):
    if march_failure is None:
        return ""
    return f"; the first mapped march had stopped: {march_failure}"


def _seed_at_crossover(saddle, masses, pes, counter, beta_c, e_ts, tol, length):
    """Index-1 orbit just below the crossover.

    A cosine drawn at the target temperature sits on the constant saddle,
    which has one negative mode per sample. The instanton leaves that saddle
    at the crossover, so the seed is the action-minimizing step along the
    unstable mode at 1.2 β_c. A Newton step is kept only while the residual
    falls and the Morse index stays 1.
    """
    from algo_index import IndexTracker
    from algo_mapped import fit_mapped, lambda_from_slope, newton_mapped
    from algo_palc import solve_from_saddle

    beta = 1.2 * float(beta_c)
    coeff, info = solve_from_saddle(
        np.asarray(saddle["x"], dtype=np.float64),
        float(e_ts),
        np.asarray(saddle["hessian"], dtype=np.float64),
        masses, beta, pes, counter, max(float(tol), 1.0e-5), 1.0e-4, 12,
        dual=False, tracker=IndexTracker(expected=1), score=False)
    found = None if not info.get("index") else info["index"].get("index")
    if found not in (None, 1):
        raise RuntimeError(f"crossover seed has index {found}")
    lam = lambda_from_slope(coeff, length=length)
    mapped = fit_mapped(coeff, lam, max(4, min(int(coeff.shape[0]), 8)))
    solved, _hist, norm = newton_mapped(
        mapped, lam, beta, masses, pes, counter, tol, e_ts,
        max_degree=16, tracker=IndexTracker(expected=1), expected_index=1)
    if norm > 1.0e-5:
        raise RuntimeError(f"crossover seed residual {norm:.3e}")
    return solved, float(lam), float(beta)


def _land_bent_branch(exc, beta_target, masses, pes, counter, saddle, tol=1.0e-6):
    """Index-1 bent orbit at the target period, continued from the pair.

    Fixed-temperature Newton on the collinear sheet stays at index 2. The
    bend amplitude is held and the period is freed, which is the pitchfork
    switch, and the resulting sheet is then marched to the target. The march
    keeps a step only while the index stays 1.
    """
    from algo_index import IndexLost, IndexTracker
    from algo_mapped import Bifurcation, chebyshev_value_derivative, map_s
    from algo_palc import _follow_bend, refine_cosines

    if not isinstance(exc, Bifurcation):
        return None
    theta = 2.0 * math.pi * np.arange(256) / 256
    path, _deriv = chebyshev_value_derivative(exc.coeff, map_s(np.cos(theta), exc.lam))
    degree = min(64, max(int(exc.coeff.shape[0]), 16))
    design = np.cos(theta[:, None] * np.arange(degree)[None, :])
    cosine, *_rest = np.linalg.lstsq(design, path, rcond=None)
    followed = _follow_bend(
        cosine, float(exc.trial_beta), masses, pes, counter,
        saddle["hessian"], saddle["energy"], tol, 1.0e-4, 64)
    if followed is None:
        return None
    coeff, info = followed
    found = None if not info.get("index") else info["index"].get("index")
    if found != 1:
        return None
    beta_now = float(info.get("beta", exc.trial_beta))
    tracker = IndexTracker(expected=1)
    while beta_now < beta_target * (1.0 - 1.0e-6):
        nxt = min(float(beta_target), beta_now * 1.08)
        try:
            coeff, info = refine_cosines(
                coeff, nxt, masses, pes, counter, saddle["hessian"], saddle["energy"],
                tol, 1.0e-4, max(int(coeff.shape[0]), 64),
                dual=False, tracker=tracker, score=False)
        except (RuntimeError, IndexLost):
            return None
        beta_now = nxt
        found = None if not info.get("index") else info["index"].get("index")
        if found not in (None, 1):
            return None
    residual = float(info.get("residual") or 1.0)
    if residual > 1.0e-5 or beta_now + 1.0e-6 < beta_target:
        return None
    info = dict(info)
    info["residual"] = residual
    info["branch_symmetry"] = int(info.get("branch_symmetry") or 2)
    return coeff, info


def _mapped_continue(seed, beta_seed, beta_target, masses, pes, counter, e_ts, length=1.0, beta_c=None, saddle=None):
    """Newton in the sinh-mapped basis, then a march in β.

    The residual bar is 1e-8. A rejected step raises; the caller does not
    score the orbit that failed it.
    """
    from algo_mapped import (
        fit_mapped,
        lambda_from_slope,
        march_colder,
        newton_mapped,
    )

    from algo_index import IndexTracker

    # A kink whose angle-steepness is the reduced temperature is linear in
    # the mapped coordinate when λ = arcsinh(sqrt(b²−1)). Try that seed at
    # the target period first. Newton keeps it only when the residual falls.
    direct = None
    # The temperature formula λ = arcsinh(sqrt(b²−1)) is the symmetric
    # one-dimensional kink. In more than one coordinate it is only a guess
    # and it can converge to a different critical point, so the march from
    # the warm orbit is the branch that is continued.
    if beta_c is not None and beta_target > beta_c and seed.shape[1] == 1:
        reduced = beta_target / beta_c
        lam_b = math.asinh(math.sqrt(max(reduced * reduced - 1.0, 0.0)))
        mode = seed[1] if seed.shape[0] > 1 else seed[0]
        norm_mode = float(np.linalg.norm(mode))
        if norm_mode > 0.0 and lam_b > 0.0:
            guess = np.zeros((4, seed.shape[1]))
            guess[0] = seed[0]
            guess[1] = mode / norm_mode * float(length) * lam_b
            try:
                # A residual already under 1e-6 is the resolved instanton. A
                # tighter Newton step is smaller than the differentiation
                # increment and shifts the amplitude enough to move ln κ by
                # more than the quadrature error.
                solved, _hist, norm = newton_mapped(
                    guess, lam_b, beta_target, masses, pes, counter, 1e-6, e_ts,
                    max_degree=8, tracker=None)
            except (RuntimeError, IndexLost):
                solved = None
            if solved is not None and norm <= 1.0e-6:
                direct = (solved, float(lam_b), float(norm), float(beta_target))
    if direct is not None:
        return direct + (1,)
    lam = lambda_from_slope(seed, length=length)
    # Four modes resolve a mild kink. A cold orbit has already grown a tail,
    # and fitting it back into four modes is what leaves the residual at
    # 1e-5. Keep the modes the cosine series resolved, up to the cap the
    # fluctuation window can use.
    degree = 4
    cold = beta_c is not None and _beyond_crossover_multiple(beta_seed, beta_c, 4)
    if cold:
        # The cosine tail is already long. Four mapped modes cannot
        # represent it, and a Newton that is not allowed to grow past the
        # fit stops at about 1e-5.
        degree = min(48, max(32, int(seed.shape[0])))
    coeff = fit_mapped(seed, lam, degree)
    from algo_mapped import Bifurcation, ResidualStagnation, follow_mapped_branch

    tracker = IndexTracker(expected=1)
    try:
        coeff, _hist, norm = newton_mapped(
            coeff, lam, beta_seed, masses, pes, counter, 1e-8, e_ts,
            max_degree=96, tracker=tracker)
    except ResidualStagnation as stalled_seed:
        # A cold fit whose force is still a tenth is the constant saddle,
        # not a missing mode. The index-1 sheet is the one that leaves the
        # crossover, so the march starts there. A residual of a few
        # thousandths is a short series, and reseeding would leave the orbit
        # that the sweep already resolved.
        if (
            saddle is None
            or beta_c is None
            or getattr(stalled_seed, "norm", 0.0) <= 1.0e-2
        ):
            raise
        coeff, lam, beta_seed = _seed_at_crossover(
            saddle, masses, pes, counter, beta_c, e_ts, 1.0e-8, length)
        tracker = IndexTracker(expected=1)

    def _march(coeff, lam, beta_seed):
        if beta_target <= beta_seed * (1.0 + 1e-8):
            solved, _hist, norm = newton_mapped(
                coeff, lam, beta_target, masses, pes, counter, 1.0e-8, e_ts,
                max_degree=max(int(coeff.shape[0]), 48), tracker=tracker, expected_index=1)
            return solved, lam, float(norm), float(beta_target)
        coeff, rows = march_colder(
            coeff, lam, beta_seed, masses, pes, counter, beta_target, 1e-8, e_ts,
            factor=1.08, max_degree=96, tracker=tracker, length=length)
        return (
            coeff,
            float(rows[-1]["lam"]),
            float(rows[-1]["residual"]),
            float(rows[-1]["beta"]),
        )

    try:
        coeff, lam, norm, beta_seed = _march(coeff, lam, beta_seed)
        symmetry = 1
    except Bifurcation as found:
        followed = follow_mapped_branch(
            found.coeff, found.lam, found.beta, found.trial_beta,
            masses, pes, counter, e_ts)
        if followed is None:
            raise
        branched, lam, beta_now, symmetry = followed
        coeff, lam, norm, beta_seed = _march(branched, lam, beta_now)
    return coeff, lam, float(norm), float(beta_seed), int(symmetry)


def _stable_mapped_log_kappa(coeff, lam, beta, masses, pes, counter, e_ts, beta_c):
    """Mapped log κ on a quadrature that has stopped moving.

    Modes below the finite-difference step are not part of the resolved
    orbit. Kept in, they move the phase eigenvalue off 1 and the primed
    Gel'fand–Yaglom ratio by several thousandths while the residual stays
    at roundoff.
    """
    from algo_mapped import mapped_log_kappa

    coeff = np.array(coeff, dtype=np.float64, copy=True)
    floor = 1.0e-6 * (1.0 + float(np.linalg.norm(coeff)))
    if coeff.shape[0] > 2:
        small = np.abs(coeff[2:]) < floor
        coeff[2:][small] = 0.0
    reduced = beta / beta_c
    nq = 512 if reduced <= 8.0 else int(min(8192, max(4096, 64 * math.ceil(reduced))))
    previous = None
    scored = None
    while nq <= 8192:
        scored = mapped_log_kappa(
            coeff, lam, beta, masses, pes, counter, e_ts, nq=nq)
        if previous is not None and abs(scored["log_kappa"] - previous) <= 1.0e-4:
            return scored
        previous = float(scored["log_kappa"])
        nxt = min(8192, nq * 2)
        if nxt == nq:
            break
        nq = nxt
    return scored


def _bordered_pitchfork(coeff, beta, phi, amplitude, masses, pes, counter, nodes):
    """Newton on F(c)=0 with the Lyapunov–Schmidt constraint φ·(c−c0)=a.

    The Jacobian is singular on the symmetric sheet. Bordering with the
    null vector makes the step unique, and the constraint holds the finite
    amplitude so the iteration cannot fall back onto that sheet.
    """
    from cc_galerkin import galerkin_cc

    c0 = coeff.reshape(-1).copy()
    phi = np.asarray(phi, dtype=np.float64)
    phi = phi / np.linalg.norm(phi)
    c = c0 + float(amplitude) * phi
    norm = None
    for _ in range(10):
        trial = c.reshape(coeff.shape)
        residual, jacobian, _energy, _weights = galerkin_cc(
            trial, beta, masses, pes, counter, True, nodes)
        r = residual.reshape(-1)
        norm = float(np.max(np.abs(r)))
        n = c.size
        matrix = np.zeros((n + 1, n + 1))
        matrix[:n, :n] = 0.5 * (jacobian + jacobian.T)
        matrix[:n, n] = phi
        matrix[n, :n] = phi
        rhs = np.empty(n + 1)
        rhs[:n] = -r
        rhs[n] = float(amplitude) - float(phi @ (c - c0))
        try:
            step = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return None
        dc = step[:n]
        length = float(np.linalg.norm(dc))
        # A full step off the symmetric sheet can leave the chart. Shorten
        # until the coordinates stay finite.
        scale = 1.0
        trial_c = c + dc
        while scale > 1.0e-3 and not np.all(np.isfinite(trial_c)):
            scale *= 0.5
            trial_c = c + scale * dc
        if not np.all(np.isfinite(trial_c)):
            return None
        c = trial_c
        if length * scale <= 1e-8 * (1.0 + np.linalg.norm(c)) and norm <= 1e-6:
            break
    solved = c.reshape(coeff.shape)
    return solved, norm


def _lyapunov_amplitudes(coeff, beta, phi, masses, pes, counter, nodes, generators):
    """Nonzero roots of the reduced bifurcation equation along `phi`.

    One frozen Jacobian at the trial period builds the auxiliary correction
    w orthogonal to `phi`. The projected residual g(a) = φ · F(c + a φ + w)
    is fit by α a + γ a³. Real pitchfork roots exist when α and γ differ in sign.
    """
    from cc_galerkin import galerkin_cc

    phi = np.asarray(phi, dtype=np.float64)
    phi = phi / np.linalg.norm(phi)
    _residual, jacobian, _energy, _weights = galerkin_cc(
        coeff, beta, masses, pes, counter, True, nodes)
    jac = 0.5 * (jacobian + jacobian.T)
    borders = [phi]
    if generators is not None and np.size(generators):
        for column in range(generators.shape[1]):
            vector = generators[:, column]
            vector = vector - phi * float(phi @ vector)
            if np.linalg.norm(vector) > 1.0e-8:
                borders.append(vector / np.linalg.norm(vector))
    border = np.column_stack(borders)
    size = jac.shape[0]
    width = border.shape[1]
    matrix = np.zeros((size + width, size + width))
    matrix[:size, :size] = jac
    matrix[:size, size:] = border
    matrix[size:, :size] = border.T

    def projected(amplitude):
        trial = coeff.reshape(-1) + float(amplitude) * phi
        residual, _jac, _e, _w = galerkin_cc(
            trial.reshape(coeff.shape), beta, masses, pes, counter, False, nodes)
        residual = residual.reshape(-1)
        rhs = np.zeros(size + width)
        rhs[:size] = -residual
        try:
            step = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return None
        correction = step[:size]
        correction = correction - phi * float(phi @ correction)
        landed = trial + correction
        residual, _jac, _e, _w = galerkin_cc(
            landed.reshape(coeff.shape), beta, masses, pes, counter, False, nodes)
        return float(phi @ residual.reshape(-1))

    eps = 1.0e-3
    positive = projected(eps)
    negative = projected(-eps)
    if positive is None or negative is None:
        return [], "auxiliary Jacobian solve failed"
    alpha = (positive - negative) / (2.0 * eps)
    cubics = []
    for amplitude in (0.02, 0.05, 0.1):
        value = projected(amplitude)
        if value is None:
            continue
        cubics.append((value - alpha * amplitude) / amplitude ** 3)
    if not cubics or alpha == 0.0:
        return [], f"alpha {alpha:.3e} had no cubic samples"
    gamma = float(np.median(cubics))
    if not math.isfinite(gamma) or alpha * gamma >= 0.0:
        return [], f"alpha {alpha:.3e} gamma {gamma:.3e} give no real pitchfork root"
    amplitude = math.sqrt(-alpha / gamma)
    if not math.isfinite(amplitude) or amplitude <= 0.0 or amplitude > 5.0:
        return [], f"alpha {alpha:.3e} gamma {gamma:.3e} amplitude {amplitude}"
    return [amplitude, -amplitude], f"alpha {alpha:.3e} gamma {gamma:.3e} amplitude {amplitude:.3e}"


def _palc_branch(coeff, beta, phi, amplitude, beta_new, masses, pes, counter, nodes):
    """Pseudo-arclength step from the index-1 orbit onto one reduced root.

    The predictor is the Lyapunov–Schmidt displacement at the colder period.
    The corrector solves F(c, β) = 0 with the tangent constraint, so the
    iteration cannot fall back onto the symmetric sheet.
    """
    from cc_galerkin import galerkin_cc, rigid_generators_cc
    from algo_index import morse_index

    phi = np.asarray(phi, dtype=np.float64)
    phi = phi / np.linalg.norm(phi)
    origin = coeff.reshape(-1)
    predictor = origin + float(amplitude) * phi
    tangent_c = float(amplitude) * phi
    tangent_beta = float(beta_new - beta)
    scale = math.sqrt(float(tangent_c @ tangent_c) + tangent_beta ** 2)
    if scale == 0.0:
        return None
    tangent_c = tangent_c / scale
    tangent_beta = tangent_beta / scale
    current = predictor.copy()
    period = float(beta_new)
    norm = None
    for _ in range(8):
        trial = current.reshape(coeff.shape)
        residual, jacobian, _energy, _weights = galerkin_cc(
            trial, period, masses, pes, counter, True, nodes)
        residual = residual.reshape(-1)
        norm = float(np.max(np.abs(residual)))
        step_beta = 1.0e-4 * max(period, 1.0)
        residual_shift, _j, _e, _w = galerkin_cc(
            trial, period + step_beta, masses, pes, counter, False, nodes)
        derivative = (residual_shift.reshape(-1) - residual) / step_beta
        size = current.size
        matrix = np.zeros((size + 1, size + 1))
        matrix[:size, :size] = 0.5 * (jacobian + jacobian.T)
        matrix[:size, size] = derivative
        matrix[size, :size] = tangent_c
        matrix[size, size] = tangent_beta
        rhs = np.empty(size + 1)
        rhs[:size] = -residual
        rhs[size] = -(float(tangent_c @ (current - predictor)) + tangent_beta * (period - beta_new))
        try:
            step = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return None
        current = current + step[:size]
        period = period + float(step[size])
        if not np.all(np.isfinite(current)) or not math.isfinite(period) or period <= 0.0:
            return None
        if np.linalg.norm(step[:size]) <= 1.0e-8 * (1.0 + np.linalg.norm(current)) and norm <= 1.0e-6:
            break
    solved = current.reshape(coeff.shape)
    residual, jacobian, _energy, _weights = galerkin_cc(
        solved, period, masses, pes, counter, True, nodes)
    norm = float(np.max(np.abs(residual)))
    if norm > 1.0e-5 or not np.all(np.isfinite(solved)):
        return None
    try:
        generators = rigid_generators_cc(solved, period, masses, nodes)
    except np.linalg.LinAlgError:
        generators = np.zeros((solved.size, 0))
    report = morse_index(0.5 * (jacobian + jacobian.T), generators)
    return solved, float(period), norm, report


def _switch_along_null(coeff, beta, masses, pes, counter, hessian, e_ts, beta_target=None):
    """Pitchfork switch: bordered Newton along a symmetric null combination.

    The amplitude is √(Δβ/β) times a dimensionless factor. The pair is
    degenerate, so the combination (v1+v2) and the difference are both
    tried. A landed index-1 orbit is then continued in β.
    """
    from algo_index import IndexTracker, morse_index
    from algo_palc import refine_cosines
    from cc_galerkin import dealias_M, galerkin_cc, rigid_generators_cc

    nodes = dealias_M(coeff.shape[0])
    _residual, jacobian, _energy, _weights = galerkin_cc(
        coeff, beta, masses, pes, counter, True, nodes)
    generators = rigid_generators_cc(coeff, beta, masses, nodes)
    symmetric = 0.5 * (jacobian + jacobian.T)
    if np.size(generators):
        eye = np.eye(symmetric.shape[0])
        proj = eye - generators @ generators.T
        symmetric = proj @ symmetric @ proj
    evals, evecs = np.linalg.eigh(symmetric)
    # The symmetry kernel (phase, and rigid motions already projected) sits
    # below a fraction of the first Matsubara spring. The pitchfork pair is
    # the next two, not whatever clears an absolute cutoff that can swallow
    # a soft physical pair.
    kernel_floor = 1.0e-3 * (2.0 * math.pi / max(float(beta), 1.0e-30)) ** 2
    order = np.argsort(np.abs(evals))
    soft = [int(i) for i in order if abs(float(evals[i])) > kernel_floor][:2]
    if len(soft) < 2:
        return None
    v1 = evecs[:, soft[0]]
    v2 = evecs[:, soft[1]]
    directions = []
    for raw in (v1 + v2, v1 - v2, v1, v2):
        nrm = float(np.linalg.norm(raw))
        if nrm > 0.0:
            directions.append(raw / nrm)
    colder = beta * 1.01
    # Lyapunov–Schmidt on each direction in the critical plane. The cubic
    # g(a) = α a + γ a³ is the reduced bifurcation equation; its nonzero
    # roots are the branches. A pseudo-arclength step from the last index-1
    # orbit lands on each root, and equivalent actions share one symmetry number.
    landed_rows = []
    seen_amp = []
    trace = []
    for phi in directions:
        amplitudes, reason = _lyapunov_amplitudes(
            coeff, colder, phi, masses, pes, counter, nodes, generators)
        trace.append(reason)
        for amplitude in amplitudes:
            if any(abs(abs(amplitude) - prev) <= 0.05 * max(prev, 1.0e-8) for prev in seen_amp):
                continue
            attempt = _palc_branch(
                coeff, beta, phi, amplitude, colder, masses, pes, counter, nodes)
            if attempt is None:
                continue
            solved, beta_hit, norm, report = attempt
            if report["index"] != 1:
                continue
            seen_amp.append(abs(amplitude))
            landed_rows.append((solved, float(beta_hit), float(norm), report))
    if not landed_rows:
        _switch_along_null.trace = "; ".join(trace)
        return None
    pair = landed_rows if len(landed_rows) >= 2 else None
    single = None if pair is not None else landed_rows[0]
    symmetry = 1
    if pair is not None:
        from algo_det import potential_integral
        from spectral import kinetic_integrals

        actions = []
        for solved, beta_hit, _norm, _report in pair:
            kinetic, _b = kinetic_integrals(solved, beta_hit, masses)
            actions.append(potential_integral(
                solved, beta_hit, pes, counter, e_ts, nodes) + kinetic)
        best = int(np.argmin(actions))
        scale = max(abs(actions[best]), 1.0)
        symmetry = sum(1 for value in actions if abs(value - actions[best]) <= 1.0e-3 * scale)
        landed = pair[best]
    else:
        landed = single
    solved, beta_now, norm, report = landed
    target = beta_now if beta_target is None else float(beta_target)
    tracker = IndexTracker(expected=1)
    while beta_now < target * (1.0 - 1.0e-8):
        nxt = min(target, beta_now * 1.08)
        try:
            solved, info = refine_cosines(
                solved, nxt, masses, pes, counter, hessian, e_ts,
                1e-6, 1e-4, max(solved.shape[0], 48),
                dual=False, tracker=tracker, score=False)
        except (StepRejected, RuntimeError, IndexLost):
            break
        beta_now = nxt
        norm = float(info.get("residual") or norm)
        report = info.get("index") or report
    return solved, float(beta_now), float(norm), report, int(symmetry)


def _march_from_eight(orbits, beta_target, masses, pes, counter, e_ts, length):
    """Index-1 orbit at the target period, continued from the converged 8 K orbit.

    A cosine fit at 5 K stops near 1e-3 at degree 96. The 8 K orbit is
    already a converged index-1 path. Beta then grows with the map, and the
    degree grows when a step stagnates. The residual floor and the β slack
    are `continuation_bounds` on that orbit: force noise times the Jacobian
    condition, and the period gap that moves the residual by less than the
    floor. Nothing here is a fixed residual or a fixed period tolerance.
    """
    from algo_index import IndexLost, IndexTracker
    from algo_mapped import (
        ResidualStagnation,
        continuation_bounds,
        fit_mapped,
        lambda_from_slope,
        march_colder,
        newton_mapped,
    )

    beta_eight = 1.0 / (KB_DEFAULT * 8.0)
    if not orbits:
        return None
    nearest = None
    gap = None
    for row, orb in orbits:
        distance = abs(float(row["beta"]) - beta_eight)
        if nearest is None or distance < gap:
            nearest, gap = (row, orb), distance
    _row, seed = nearest
    lam = lambda_from_slope(seed, length=length)
    degree = min(48, max(32, int(seed.shape[0])))
    coeff = fit_mapped(seed, lam, degree)
    opening = continuation_bounds(coeff, lam, beta_eight, masses, pes, counter)
    if not math.isfinite(opening["residual"]) or beta_target <= beta_eight + opening["beta"]:
        return None
    tracker = IndexTracker(expected=1)
    try:
        coeff, _hist, norm = newton_mapped(
            coeff, lam, beta_eight, masses, pes, counter, opening["residual"], e_ts,
            max_degree=96, tracker=tracker, expected_index=1)
    except (ResidualStagnation, IndexLost):
        return None
    landed = continuation_bounds(coeff, lam, beta_eight, masses, pes, counter)
    if norm > landed["residual"]:
        return None
    if tracker.history and int(tracker.history[-1]["index"]) != 1:
        return None
    try:
        coeff, rows = march_colder(
            coeff, lam, beta_eight, masses, pes, counter, beta_target,
            landed["residual"], e_ts,
            factor=1.08, max_degree=128, tracker=tracker, length=length,
            beta_slack=landed["beta"], scale_period=True)
    except (ResidualStagnation, IndexLost):
        return None
    if not rows:
        return None
    final = rows[-1]
    if not final.get("accepted"):
        return None
    checked = continuation_bounds(
        final["coeff"], final["lam"], final["beta"], masses, pes, counter)
    if float(final["residual"]) > checked["residual"]:
        return None
    if float(final["beta"]) + checked["beta"] < beta_target:
        return None
    if final.get("index") not in (None, 1):
        return None
    return coeff, float(final["lam"]), float(final["residual"]), float(final["beta"]), 1


def rate(pes, saddle, minima, temperatures):
    """Instanton rate at each temperature.

    `pes(x, deriv)` returns energy, gradient (`dV`, not the force) and, when
    `deriv >= 2`, the Hessian. A missing Hessian is a difference of gradients.
    `saddle` and each minimum provide `x` and, optionally, `energy`, `hessian`
    and `masses`. Temperatures are in kelvin.

    Above the crossover the returned `log_kappa` is the uniform transmission
    on the unstable-mode cut. Wigner and Bell values are recorded beside it.
    Below the crossover it is the index-1 instanton. The Hill determinant
    omits the phase mode and the rigid invariances of the potential, and only
    when each omitted eigenvalue is a numerical zero. The cosine count is the
    first one `truncation_allows_stop` accepts. Uncertainty is that majorant
    when it certifies, and the last change in `ln κ` otherwise.
    """
    pes = _as_batch_pes(pes)
    counter = CallCounter()
    checked = validate(pes, saddle, minima)
    masses = checked["masses"]
    saddle_g = checked["saddle"]
    reactant = min(checked["minima"], key=lambda geo: geo["energy"])
    barrier = saddle_g["energy"] - reactant["energy"]
    omega = checked["omega"]
    beta_c = 2.0 * math.pi / omega
    t_c = 1.0 / (KB_DEFAULT * beta_c)
    ev_r, ext_r, _ = _project_spectrum(reactant["hessian"], masses, reactant["x"])
    ev_s, ext_s, _ = _project_spectrum(saddle_g["hessian"], masses, saddle_g["x"])
    omega_r, _ = _frequencies(ev_r, ext_r)
    omega_ts, _ = _frequencies(ev_s, ext_s)
    tol = action_tolerance()
    tail_tol = LN_KAPPA_TARGET
    temperatures = [float(t) for t in temperatures]
    points = []
    below = sorted(t for t in temperatures if t < t_c * (1.0 - 1.0e-9))
    above = [t for t in temperatures if t >= t_c * (1.0 - 1.0e-9)]
    # The barrier sample bounds the instanton tail. Above the crossover the
    # rate is the harmonic TST transmission and does not use it.
    shape = (
        _shape_of(pes, saddle_g["x"], checked["mode"], masses, checked["minima"], counter)
        if below
        else {"hess": 0.0, "hess_lip": 0.0, "gap": None, "length": 0.0}
    )
    spent = counter.as_dict()

    def _emit(*args, **kwargs):
        nonlocal spent
        now = counter.as_dict()
        kwargs["calls"] = {key: now[key] - spent[key] for key in now}
        points.append(_point(*args, **kwargs))
        spent = now

    for temperature in above:
        beta = 1.0 / (KB_DEFAULT * temperature)
        wigner, bell = _bell_wigner(beta, omega)
        try:
            uniform, uniform_unc = _uniform_kappa(omega, barrier, beta)
        except (ValueError, FloatingPointError) as exc:
            _emit(
                temperature, beta, "above", None, None, None,
                {"map_alpha": 0.0, "dealias": "3/2"}, error=str(exc))
            continue
        log_kappa = math.log(uniform) if uniform > 0.0 else float("-inf")
        log_k_cl = _classical_log_k(beta, barrier, omega_r, omega_ts)
        _emit(
            temperature, beta, "above", log_kappa, uniform_unc, log_kappa + log_k_cl,
            {
                "cosines": 0,
                "map_alpha": 0.0,
                "dealias": "3/2",
                "matsubara_cap": None,
                "logdet_route": None,
                "wigner": float(wigner),
                "bell": None if not math.isfinite(bell) else float(bell),
                "log_k_htst": _quantum_log_k(beta, barrier, omega_r, omega_ts),
                "omega": float(omega),
                "certified": True,
            },
        )
    if below:
        coldest = min(below)
        # Modes through a few curvature times at the coldest period. The
        # uniform angle is one of the candidates `choose_map_alpha` ranks.
        ratio = t_c / coldest
        # The count follows the period. A tail that stops improving ends the
        # growth before this bound, and a rejected step is a refusal rather
        # than a walk up in temperature.
        k_max = int(min(96, max(32, math.ceil(8.0 * ratio))))
        alpha_derived = map_alpha(1.0 / (KB_DEFAULT * coldest), omega)
        swept = None
        stall = None
        swept_curve = None
        swept_orbit = None
        swept_beta = None
        try:
            swept = sweep_curve(
                pes, saddle_g, checked["minima"], masses,
                t_final=coldest, delta=0.08, tol=1e-5, adjoint_tol=1e-4,
                k_max=k_max, phi_target=0.2, dual=False, max_steps=80, score=False,
            )
        except (RuntimeError, StepRejected, IndexLost) as exc:
            stall = exc
            swept_curve = getattr(exc, "curve", None)
            swept_orbit = getattr(exc, "orbit", None)
            swept_beta = getattr(exc, "beta", None)
        else:
            swept_curve = swept["curve"]
            swept_orbit = swept["orbit"]
            swept_beta = swept["curve"][-1]["beta"] if swept["curve"] else None
        orbits = [] if swept is None else list(zip(swept["curve"], swept["orbits"]))
        tracker_ok = swept["index_unchanged"] if swept is not None else False
        for temperature in below:
            beta = 1.0 / (KB_DEFAULT * temperature)
            basis = "cosine"
            lam = None
            coeff = None
            info = {"residual": None}
            failure = None
            mapped_norm = None
            colder = swept_beta is None or beta > swept_beta * (1.0 + 1e-6)
            width = int(np.asarray(masses).shape[0])
            length = math.sqrt(2.0 * max(barrier, 0.0) / max(omega * omega, 1.0e-30))
            if colder:
                lost = None if stall is None else getattr(stall, "index_lost", None)
                switched = None
                if (
                    lost is not None
                    and _degenerate_pair(lost.lowest)
                    and swept_orbit is not None
                ):
                    switched = _switch_along_null(
                        swept_orbit, swept_beta, masses, pes, counter,
                        saddle_g["hessian"], saddle_g["energy"], beta_target=beta)
                if switched is not None and switched[1] + 1e-8 >= beta:
                    coeff, _beta_sw, norm, _report, symmetry = switched
                    info = {"residual": norm, "branch_symmetry": int(symmetry)}
                elif (
                    width >= 6
                    and width % 3 == 0
                    and lost is not None
                    and _degenerate_pair(lost.lowest)
                ):
                    # The dense mapped Jacobian is the cold one-dimensional
                    # march. On a molecule the stall is the pitchfork, and the
                    # null-vector step above is the branch switch.
                    ended = 1.0 / (KB_DEFAULT * swept_beta) if swept_beta else float("nan")
                    ev = None if lost is None else lost.lowest
                    if switched is None:
                        reached = (
                            " The reduced equation did not land an index-1 orbit"
                            f" ({getattr(_switch_along_null, 'trace', '')})."
                        )
                    else:
                        reached = (
                            f" The null-vector step reached {1.0 / (KB_DEFAULT * switched[1]):.3f} K"
                            f" at index {switched[3]['index']}."
                        )
                    failure = (
                        f"index-1 sheet ends at {ended:.3f} K"
                        f" (eigenvalues {ev}).{reached}"
                        " Temperatures below that are past the symmetry-breaking pitchfork."
                    )
                elif stall is not None and (
                    "no bent index-1 branch" in str(stall)
                    or "subcritical" in str(stall)
                    or "supercritical" in str(stall)
                    or "continuation" in str(stall)
                    or "collapsed" in str(stall)
                    or "Newton-Krylov" in str(stall)
                ):
                    failure = str(stall)
                elif swept_orbit is not None and swept_beta is not None:
                    try:
                        coeff, lam, norm, beta_reached, symmetry = _mapped_continue(
                            swept_orbit, swept_beta, beta, masses, pes, counter,
                            saddle_g["energy"], length=length, beta_c=beta_c,
                            saddle=saddle_g)
                    except (RuntimeError, IndexLost) as exc:
                        landed = _land_bent_branch(
                            exc, beta, masses, pes, counter, saddle_g)
                        if landed is None:
                            failure = str(exc)
                            mapped_norm = getattr(exc, "norm", mapped_norm)
                        else:
                            coeff, info = landed
                            basis = "cosine"
                            failure = None
                    else:
                        if beta_reached + 1e-6 < beta or norm > 1.0e-8:
                            mapped_norm = float(norm)
                            failure = (
                                f"mapped residual {norm:.3e} at beta {beta_reached:.6e};"
                                " an unconverged orbit is not scored"
                            )
                        else:
                            basis = "mapped"
                            info = {"residual": norm, "branch_symmetry": int(symmetry)}
                else:
                    failure = str(stall) if stall is not None else "the sweep did not reach this temperature"
            else:
                marched = False
                march_failure = None
                if (
                    beta_c
                    and _beyond_crossover_multiple(beta, beta_c, 4)
                    and swept_orbit is not None
                    and swept_beta is not None
                ):
                    try:
                        coeff, lam, norm, beta_reached, symmetry = _mapped_continue(
                            swept_orbit, swept_beta, beta, masses, pes, counter,
                            saddle_g["energy"], length=length, beta_c=beta_c,
                            saddle=saddle_g)
                    except (RuntimeError, IndexLost) as exc:
                        landed = _land_bent_branch(
                            exc, beta, masses, pes, counter, saddle_g)
                        if landed is None:
                            march_failure = str(exc)
                            mapped_norm = getattr(exc, "norm", mapped_norm)
                        else:
                            coeff, info = landed
                            basis = "cosine"
                            marched = True
                    else:
                        if norm <= 1.0e-8 and beta_reached + 1.0e-6 >= beta:
                            basis = "mapped"
                            info = {"residual": float(norm), "branch_symmetry": int(symmetry)}
                            marched = True
                        else:
                            mapped_norm = float(norm)
                            march_failure = (
                                f"mapped residual {norm:.3e} at beta {beta_reached:.6e};"
                                " an unconverged orbit is not scored"
                            )
                seed = swept_orbit
                best = -1.0
                seed_beta = swept_beta
                seed_res = None
                for row, orb in orbits:
                    if row["beta"] <= beta * (1.0 + 1e-8) and row["beta"] > best:
                        best = row["beta"]
                        seed = orb
                        seed_beta = row["beta"]
                        seed_res = row.get("residual")
                cosine_ok = bool(marched)
                if not marched:
                    # A refused shortcut is not a refusal of this temperature.
                    # The stages below set `failure` when they fail themselves.
                    failure = None
                    try:
                        from algo_palc import _lift
                        lifted = seed
                        floor_k = min(max(k_max, 64), max(seed.shape[0], 32))
                        if seed.shape[0] < floor_k:
                            lifted = _lift(seed, floor_k)
                        coeff, info = refine_cosines(
                            lifted, beta, masses, pes, counter, saddle_g["hessian"],
                            saddle_g["energy"], 1e-6, tail_tol, max(k_max, 64),
                            dual=False, tracker=None, score=False,
                        )
                        residual = float(info.get("residual") or 1.0)
                        resolved = not (_beyond_crossover_multiple(beta, beta_c, 8) and coeff.shape[0] < 24)
                        cosine_ok = residual <= 1.0e-6 and resolved
                    except (StepRejected, RuntimeError, IndexLost):
                        cosine_ok = False
                        coeff = None
                if not cosine_ok and not marched:
                    # The rejected cosine Newton is not a rate. Continue the
                    # closest resolved orbit. A cold series that already has
                    # the tail is the seed; walking back to the crossover
                    # repeats the whole march.
                    warm, warm_beta = None, None
                    for row, orb in orbits:
                        if row["beta"] > beta * (1.0 + 1e-8):
                            continue
                        if row.get("residual") is None or row["residual"] > 1.0e-5:
                            continue
                        if _beyond_crossover_multiple(row["beta"], beta_c, 8) and row["cosines"] < 24:
                            continue
                        if warm_beta is None or row["beta"] > warm_beta:
                            warm, warm_beta = orb, row["beta"]
                    if warm is None:
                        warm, warm_beta = seed, seed_beta
                    try:
                        coeff, lam, norm, beta_reached, symmetry = _mapped_continue(
                            warm, warm_beta, beta, masses, pes, counter,
                            saddle_g["energy"], length=length, beta_c=beta_c,
                            saddle=saddle_g)
                    except (RuntimeError, IndexLost) as exc:
                        landed = _land_bent_branch(
                            exc, beta, masses, pes, counter, saddle_g)
                        if landed is None:
                            failure = (
                                f"cosine Newton rejected and the mapped march did not converge: {exc}"
                                + _earlier_march(march_failure)
                            )
                            mapped_norm = getattr(exc, "norm", mapped_norm)
                        else:
                            coeff, info = landed
                            basis = "cosine"
                            failure = None
                    else:
                        if norm > 1.0e-8 or beta_reached + 1e-6 < beta:
                            mapped_norm = float(norm)
                            failure = (
                                f"mapped residual {norm:.3e} at beta {beta_reached:.6e};"
                                " an unconverged orbit is not scored"
                                + _earlier_march(march_failure)
                            )
                        else:
                            basis = "mapped"
                            info = {"residual": norm, "branch_symmetry": int(symmetry)}
            if (
                (failure is not None or coeff is None)
                and temperature < 8.0
                and mapped_norm is not None
                and mapped_norm <= 1.0e-2
                and width >= 6
            ):
                rescued = _march_from_eight(
                    orbits, beta, masses, pes, counter, saddle_g["energy"], length)
                if rescued is not None:
                    coeff, lam, norm, _reached, symmetry = rescued
                    basis = "mapped"
                    info = {"residual": float(norm), "branch_symmetry": int(symmetry)}
                    failure = None
            if failure is not None or coeff is None:
                _emit(
                    temperature, beta, "below", None, None, None,
                    {
                        "map_alpha": 0.0 if basis == "cosine" else None,
                        "dealias": "3/2" if basis == "cosine" else "sinh",
                        "k_max": k_max,
                        "index_unchanged": tracker_ok,
                    },
                    error=failure or "no converged orbit",
                )
                continue
            if basis == "mapped":
                mol = masses.shape[0] >= 6 and masses.shape[0] % 3 == 0
                if mol:
                    from algo_mapped import chebyshev_value_derivative, map_s
                    theta = 2.0 * math.pi * np.arange(256) / 256
                    path, _ = chebyshev_value_derivative(coeff, map_s(np.cos(theta), lam))
                    design = np.cos(theta[:, None] * np.arange(64)[None, :])
                    fitted, _, _, _ = np.linalg.lstsq(design, path, rcond=None)
                    coeff = fitted
                    basis = "cosine"
                    scored = _score(
                        coeff, beta, masses, pes, counter, saddle_g["energy"], 0.0, shape,
                        x_ts=saddle_g["x"], h_ts=saddle_g["hessian"])
                else:
                    from algo_mapped import chebyshev_value_derivative, map_s

                    n_fit = 512
                    theta = 2.0 * math.pi * np.arange(n_fit) / n_fit
                    path, _deriv = chebyshev_value_derivative(coeff, map_s(np.cos(theta), lam))
                    design = np.cos(theta[:, None] * np.arange(64)[None, :])
                    fitted, *_rest = np.linalg.lstsq(design, path, rcond=None)
                    fit_err = float(np.max(np.abs(design @ fitted - path)))
                    refined = None
                    residual = None
                    if fit_err <= 1.0e-4:
                        # The fit is a path, not a critical point. The Hill
                        # kernel is a numerical zero only after the cosine
                        # residual is under the same 1e-6 gate as the rate.
                        try:
                            refined, rinfo = refine_cosines(
                                fitted, beta, masses, pes, counter,
                                saddle_g["hessian"], saddle_g["energy"],
                                1e-6, tail_tol, max(int(fitted.shape[0]), 64),
                                dual=False, tracker=None, score=False)
                            residual = float(rinfo.get("residual") or 1.0)
                        except (StepRejected, RuntimeError, IndexLost):
                            refined = None
                    if refined is not None and residual is not None and residual <= 1.0e-6:
                        coeff = refined
                        basis = "cosine"
                        info = {"residual": residual}
                        scored = _score(
                            coeff, beta, masses, pes, counter, saddle_g["energy"], 0.0, shape,
                            x_ts=saddle_g["x"], h_ts=saddle_g["hessian"])
                    elif width > 1 and float(info.get("residual") or 1.0) <= 1.0e-6:
                        from algo_det import mapped_hill_assembly

                        try:
                            reference = mapped_hill_assembly(
                                coeff, lam, beta, masses, pes, counter,
                                saddle_g["energy"], saddle_g["hessian"], n_external=0)
                        except SymmetryKernelError as exc:
                            scored = _kernel_failure(exc)
                        else:
                            scored = {
                                "log_kappa": float(reference["log_kappa"]),
                                "action": float(reference["action"]),
                                "b_int": float(reference["b_int"]),
                                "jacobian": math.sqrt(max(reference["b_int"], 0.0)) / 2.0,
                                "phase": float(reference["phase"]),
                                "separation": None,
                                "flat_pair": False,
                                "bound": None,
                                "logdet_route": "hill",
                                "beads": 0,
                                "fluctuation": reference,
                            }
                    else:
                        scored = {
                            "log_kappa": None,
                            "bound": None,
                            "logdet_route": "mapped",
                            "jacobian": None,
                            "fluctuation": None,
                        }
                        stable = _stable_mapped_log_kappa(
                            coeff, lam, beta, masses, pes, counter, saddle_g["energy"], beta_c)
                        scored["log_kappa"] = float(stable["log_kappa"])
                        scored["jacobian"] = math.sqrt(max(stable["b_int"], 0.0)) / 2.0
            else:
                _fill_gap(coeff, beta, masses, pes, counter, 0.0, shape)
                from algo_det import eigenvalues_stable
                from algo_palc import _lift

                previous = None
                scored = None
                for _ in range(5):
                    scored = _score(
                        coeff, beta, masses, pes, counter, saddle_g["energy"], 0.0, shape,
                        x_ts=saddle_g["x"], h_ts=saddle_g["hessian"])
                    dropped = (scored.get("fluctuation") or {}).get("dropped") or []
                    if not scored.get("kernel_error"):
                        break
                    if previous is not None and eigenvalues_stable(previous, dropped):
                        break
                    if coeff.shape[0] >= 80:
                        break
                    grown = _lift(coeff, min(80, int(coeff.shape[0]) + 8))
                    try:
                        coeff, info = refine_cosines(
                            grown, beta, masses, pes, counter, saddle_g["hessian"],
                            saddle_g["energy"], 1e-6, tail_tol, int(grown.shape[0]),
                            dual=False, tracker=None, score=False)
                    except (StepRejected, RuntimeError, IndexLost):
                        break
                    if float(info.get("residual") or 1.0) > 1.0e-6:
                        break
                    previous = dropped
            if (
                basis == "cosine"
                and width > 1
                and scored.get("kernel_error")
                and "not a numerical zero" in scored["kernel_error"]
            ):
                # The uniform series can be stationary while its phase
                # eigenvalue is still moving. The mapped series is the
                # refinement, and it stops on its own dropped-set stability.
                from algo_det import mapped_hill_assembly
                from algo_mapped import ResidualStagnation, fit_mapped, lambda_from_slope, newton_mapped

                lam_try = lambda_from_slope(coeff, length=length)
                fitted = fit_mapped(coeff, lam_try, max(4, min(int(coeff.shape[0]), 16)))
                try:
                    solved, _hist, norm = newton_mapped(
                        fitted, lam_try, beta, masses, pes, counter, 1.0e-8,
                        saddle_g["energy"], max_degree=64, tracker=None)
                    reference = mapped_hill_assembly(
                        solved, lam_try, beta, masses, pes, counter,
                        saddle_g["energy"], saddle_g["hessian"], n_external=0)
                except (ResidualStagnation, SymmetryKernelError, RuntimeError) as exc:
                    scored["kernel_error"] = f"{scored['kernel_error']} Mapped refinement: {exc}"
                else:
                    if norm <= 1.0e-6:
                        basis = "mapped"
                        lam = lam_try
                        coeff = solved
                        info = {"residual": float(norm)}
                        scored = {
                            "log_kappa": float(reference["log_kappa"]),
                            "bound": None,
                            "logdet_route": "hill",
                            "jacobian": math.sqrt(max(reference["b_int"], 0.0)) / 2.0,
                            "fluctuation": reference,
                        }
            if scored.get("kernel_error"):
                _emit(
                    temperature, beta, "below", None, None, None,
                    {
                        "residual": info.get("residual"),
                        "dropped": (scored.get("fluctuation") or {}).get("dropped"),
                    },
                    error=scored["kernel_error"],
                )
                continue
            bound = scored["bound"]
            certified = bool(
                bound is not None and bound.get("stable") and bound["ln_kappa"] <= 1.0e-4
            )
            uncertainty = None if bound is None or not bound.get("stable") else float(bound["ln_kappa"])
            if float(info.get("residual") or 0.0) > 2.0e-5:
                _emit(
                    temperature, beta, "below", None, uncertainty, None,
                    {"k_max": k_max, "residual": info.get("residual"), "certified": False},
                    error=(
                        f"projected action gradient {info.get('residual')} is above 2e-5;"
                        " the orbit is not scored"
                    ),
                )
                continue
            log_k_cl = _classical_log_k(beta, barrier, omega_r, omega_ts)
            logk = scored["log_kappa"]
            if swept is not None and int(swept.get("branch_symmetry") or 1) > 1:
                info["branch_symmetry"] = int(swept["branch_symmetry"])
            branch_symmetry = int(info.get("branch_symmetry") or 1)
            if branch_symmetry > 1 and logk is not None:
                logk = float(logk) + math.log(float(branch_symmetry))
            bead = None
            bead_coeff = coeff if basis == "cosine" else None
            if basis == "mapped" and width <= 6:
                from algo_mapped import chebyshev_value_derivative, map_s

                n_fit = 1024
                theta = 2.0 * math.pi * np.arange(n_fit) / n_fit
                path, _deriv = chebyshev_value_derivative(coeff, map_s(np.cos(theta), lam))
                design = np.cos(theta[:, None] * np.arange(96)[None, :])
                fitted, *_rest = np.linalg.lstsq(design, path, rcond=None)
                if float(np.max(np.abs(design @ fitted - path))) <= 1.0e-4:
                    bead_coeff = fitted
            if bead_coeff is not None:
                bead = _bead_separation(
                    bead_coeff, beta, masses, pes, saddle_g["energy"], saddle_g["hessian"])
            certified_stop = None
            if basis == "cosine" and shape.get("gap"):
                certified_stop = optional_mapped_stop(
                    lambda _alpha, coeff=coeff: coeff,
                    [0.0, float(alpha_derived)],
                    beta, masses,
                    (shape["hess"], shape["hess_lip"], shape["gap"] or 0.0),
                    tail_tol,
                )
            _emit(
                temperature, beta, "below", logk, uncertainty, None if logk is None else logk + log_k_cl,
                {
                    "cosines": int(coeff.shape[0]),
                    "map_alpha": 0.0 if basis == "cosine" else float(lam or 0.0),
                    "map_alpha_derived": float(alpha_derived),
                    "map_candidates": [0.0, float(alpha_derived)],
                    "dealias": "3/2" if basis == "cosine" else "sinh",
                    "k_max": k_max,
                    "logdet_route": scored["logdet_route"],
                    "jacobian": scored["jacobian"],
                    "residual": info.get("residual"),
                    "branch_symmetry": int(info.get("branch_symmetry") or 1),
                    "certified": certified,
                    "certified_cosines": None if certified_stop is None else int(certified_stop[1]),
                    "certified_alpha": None if certified_stop is None else float(certified_stop[0]),
                    "index_unchanged": tracker_ok,
                    "reduced_b": float(beta / beta_c),
                    "continuation_seconds": None if swept is None else swept.get("seconds"),
                    "fluctuation_sequence": None if not scored.get("fluctuation") else scored["fluctuation"].get("sequence"),
                    "fluctuation_sequence_bare": None if not scored.get("fluctuation") else scored["fluctuation"].get("sequence_bare"),
                    "log_rot": None if not scored.get("fluctuation") else scored["fluctuation"].get("log_rot"),
                    "log_2sinh": None if not scored.get("fluctuation") else scored["fluctuation"].get("log_2sinh"),
                    "raw": None if not scored.get("fluctuation") else scored["fluctuation"].get("raw"),
                    "modes": None if not scored.get("fluctuation") else scored["fluctuation"].get("modes"),
                    "dropped": None if not scored.get("fluctuation") else scored["fluctuation"].get("dropped"),
                    "kernel_next": None if not scored.get("fluctuation") else scored["fluctuation"].get("next"),
                    "kernel_floor": None if not scored.get("fluctuation") else scored["fluctuation"].get("kernel_floor"),
                    "richardson": None if not scored.get("fluctuation") else scored["fluctuation"].get("richardson"),
                    "action": None if not scored.get("fluctuation") else scored["fluctuation"].get("action"),
                    "log_kappa_bead": None if bead is None else bead["log_kappa"],
                    "bead_bulk": None if bead is None else bead["bulk"],
                    "bead_weight": None if bead is None else bead["weight"],
                    "bead_err": None if bead is None else bead["bulk_err"],
                },
            )
    points.sort(key=lambda row: -row["temperature_K"])
    return {
        "t_crossover": float(t_c),
        "omega": float(omega),
        "beta_c": float(beta_c),
        "barrier": float(barrier),
        "calls": counter.as_dict(),
        "points": points,
    }
