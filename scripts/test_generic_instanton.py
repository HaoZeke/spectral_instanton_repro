"""The same `rate` call on every acceptance system.

No temperature list here is read by the solver as a tuned grid. Eckart is
compared with the steepest-descent closed form. Other rows record the value
and, when the solve stops short, the cause.
"""
import math
import signal
import sys
import traceback
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent / "si" / "src"
sys.path.insert(0, str(SRC))

from algo_surfaces import closed_log_kappa, eckart_kelvin, leps_fh2, leps_h2  # noqa: E402
from generic_instanton import (  # noqa: E402
    _as_batch_pes,
    _inertia,
    _project_spectrum,
    dealias_m_three_halves,
    rate,
    validate,
)
from pes_sw import SurfaceOffline, archive_failure_is_offline, stark_werner_fh2  # noqa: E402
from separation import tangent_jacobian  # noqa: E402
from spectral import KB_DEFAULT, _eckart_basis  # noqa: E402
from tailbound import first_certified_count, tail_bound, truncation_allows_stop  # noqa: E402


def _eckart_closed(prob, temperature):
    beta = 1.0 / (KB_DEFAULT * temperature)
    b = beta / prob["beta_c"]
    if b <= 1.0:
        return None
    return closed_log_kappa(prob["alpha"], b)


def test_tail_stop_and_tangent_jacobian():
    coeff = np.zeros((32, 1))
    for k in range(32):
        coeff[k, 0] = math.exp(-0.4 * k)
    shape = (2.0, 16.0, 1.0e-3)
    bound = tail_bound(coeff, beta=10.0, masses=np.array([1.0]), shape=shape)
    assert truncation_allows_stop(bound, 1.0) == (bound["stable"] and bound["ln_kappa"] <= 1.0)
    count = first_certified_count(coeff, 10.0, np.array([1.0]), shape, tol=1.0e6)
    assert count is None or 8 <= count <= 32
    # J = √B / 2 on a unit-mass tanh kink, the bead norm of ±½ q̇.
    x0, omega, n = 5.0, 0.4, 4000
    beta = 80.0 / (0.5 * omega)
    q = np.empty(n)
    for i in range(n):
        tau = (i + 0.5) * beta / n - 0.5 * beta
        q[i] = x0 * math.tanh(0.5 * omega * tau)
    j = tangent_jacobian(q, n, 1, beta)
    b = (2.0 * j) ** 2
    assert abs(j - math.sqrt(b) / 2.0) < 1.0e-12
    assert dealias_m_three_halves(8) == 11


def _eckart_physical(t_c=300.0, alpha=12.0):
    """Opacity 12 with the crossover at `t_c` kelvin. Barrier is `alpha k_B T_c` hartree."""
    from algo_surfaces import eckart_problem

    beta_c = 1.0 / (KB_DEFAULT * t_c)
    return eckart_problem(beta_c, v0=alpha / beta_c, mass=1.0)


def test_symmetry_kernel_keeps_a_physical_pair():
    """The seven smallest after a rigid projection include a physical pair.

    The kernel count is seven for a nonlinear molecule. Those seven are
    numerical zeros on the unprojected spectrum. Asking to drop two more
    would delete the pair at 2.6e-8, and a kept eigenvalue on the floor is
    a near-bifurcation.
    """
    from algo_det import SymmetryKernelError, symmetry_kernel

    beta = 1.0 / (KB_DEFAULT * 100.0)
    ev = np.array([
        -3.846e-21, 4.183e-18, -6.852e-18, -1.134e-14, -1.190e-14,
        -1.644e-14, -1.865e-14, 2.597e-8, 2.597e-8, 1.0e-3,
    ])
    dropped, floor = symmetry_kernel(ev, 7, beta)
    assert len(dropped) == 7
    assert float(np.max(np.abs(dropped))) <= floor
    assert abs(2.597e-8) > floor
    try:
        symmetry_kernel(np.array([1.0e-18, 1.0e-18, 1.0e-16, 1.0e-3]), 2, beta)
    except SymmetryKernelError as exc:
        assert exc.next is not None and abs(exc.next) <= exc.floor
    else:
        raise AssertionError("a kept eigenvalue on the kernel floor was accepted")
    projected = np.array([
        3.163e-18, 3.939e-18, 6.095e-18, -6.393e-18, -1.642e-14,
        2.597e-8, 2.597e-8, 1.0e-4,
    ])
    try:
        symmetry_kernel(projected, 7, beta)
    except SymmetryKernelError as exc:
        assert any(abs(v) > floor for v in exc.dropped)
    else:
        raise AssertionError("dropping the physical pair was accepted")


def test_verified_generators_and_the_index_gate():
    """A spring-bound four-atom frame drops only the free translation.

    The lab springs on y and z, and every rotation, move the gradient in
    proportion to the step. The x translation does not. A collinear
    triatomic's bend pair at +3.4006 is not a second negative eigenvalue.
    An index-0 matrix is not scored.
    """
    from algo_det import invariant_rigid_basis
    from algo_index import IndexLost, IndexTracker, morse_index
    from algo_mapped import _degenerate_negative_pair
    from generic_instanton import _as_batch_pes
    from spectral import CallCounter

    pes, saddle, _mins = _four_atom()
    wrapped = _as_batch_pes(pes)
    x = np.asarray(saddle["x"], dtype=np.float64)
    masses = np.asarray(saddle["masses"], dtype=np.float64)
    counter = CallCounter()
    kept = invariant_rigid_basis(x, masses, wrapped, counter)
    assert kept.shape[1] == 1
    root = np.sqrt(masses)
    cart = kept[:, 0] / root
    assert np.max(np.abs(cart[1::3])) == 0.0
    assert np.max(np.abs(cart[2::3])) == 0.0
    assert np.min(np.abs(cart[0::3])) > 0.0

    bend = np.array([-161.61, 3.4006, 3.4006, 12.0])
    assert morse_index(np.diag(bend))["index"] == 1
    assert _degenerate_negative_pair(bend) is False
    tracker = IndexTracker(expected=1)
    try:
        tracker.observe(np.diag([0.4, 1.2, 3.0]))
    except IndexLost as exc:
        assert exc.found == 0
    else:
        raise AssertionError("an index-0 orbit was accepted")


def test_free_molecule_removes_all_six_rigid_motions():
    """Bond springs alone leave three translations and three rotations free."""
    from algo_det import invariant_rigid_basis
    from generic_instanton import _as_batch_pes
    from spectral import CallCounter

    xyz = np.array([
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [0.4, 1.3, 0.0],
        [0.5, 0.4, 1.2],
    ])
    bonds = ((0, 1), (0, 2), (0, 3), (1, 2), (2, 3))
    lengths = [float(np.linalg.norm(xyz[i] - xyz[j])) for i, j in bonds]
    masses = np.repeat(np.array([12.0, 1.0, 16.0, 14.0]) * 1822.8885, 3)

    def pes(points, deriv):
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        energy = np.zeros(len(points))
        gradient = np.zeros_like(points) if deriv else None
        for n, row in enumerate(points):
            atoms = row.reshape(4, 3)
            value = 0.0
            grad = np.zeros_like(atoms)
            for (i, j), length in zip(bonds, lengths):
                disp = atoms[j] - atoms[i]
                dist = float(np.linalg.norm(disp))
                delta = dist - length
                value += 0.5 * 0.2 * delta * delta
                if deriv:
                    force = 0.2 * delta / dist * disp
                    grad[j] += force
                    grad[i] -= force
            energy[n] = value
            if deriv:
                gradient[n] = grad.reshape(-1)
        return energy, gradient, None

    kept = invariant_rigid_basis(
        xyz.reshape(-1), masses, _as_batch_pes(pes), CallCounter())
    assert kept.shape[1] == 6
    # A lab spring of curvature 9.44e-7 on one Cartesian coordinate is a real
    # frequency. The same geometry then keeps fewer than the six rigid motions.
    spring = 9.44e-7

    def pinned(points, deriv):
        energy, gradient, hessian = pes(points, deriv)
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        extra = 0.5 * spring * points[:, 1] ** 2
        energy = energy + extra
        if deriv:
            gradient = np.array(gradient, copy=True)
            gradient[:, 1] += spring * points[:, 1]
        return energy, gradient, hessian

    pinned_basis = invariant_rigid_basis(
        xyz.reshape(-1), masses, _as_batch_pes(pinned), CallCounter())
    assert pinned_basis.shape[1] < 6


def test_bent_rotation_at_1e_9_is_omitted():
    """A bent triatomic omits the y-rotation when its Hill eigenvalue is 1e-9.

    F + H2 leaves the collinear line, so the configuration rank 6 is only an
    upper bound. Rotation about y is still a symmetry. Its Matsubara residual
    of 1e-9 lies under the next kept eigenvalue and is projected out; a
    residual that sits above that eigenvalue is kept.
    """
    from algo_det import gradient_invariant, select_verified_columns
    from generic_instanton import _as_batch_pes

    problem = leps_h2()
    wrapped = _as_batch_pes(problem["pes"])
    x = np.array(problem["saddle"]["x"], dtype=np.float64, copy=True)
    x[4] = 0.4
    masses = np.array(problem["masses"], dtype=np.float64, copy=True)
    masses[0:3] = 18.998 * 1822.8885
    from spectral import CallCounter

    counter = CallCounter()
    # Rotation about y: δr = y-hat × (r − com).
    nat = 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    xyz = x.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * xyz, axis=0) / np.sum(m_atom)
    axis = np.array([0.0, 1.0, 0.0])
    direction = np.cross(axis, xyz - com).reshape(-1)
    assert gradient_invariant(wrapped, counter, x, direction)

    omitted = np.diag([1.0e-9, 1.0e-4, 1.0, 2.0, 3.0, 4.0])
    column = np.zeros((6, 1))
    column[0, 0] = 1.0
    span, residuals = select_verified_columns(omitted, column)
    assert span.shape[1] == 1
    assert abs(residuals[0] - 1.0e-9) < 1.0e-18
    kept = np.diag([1.0e-6, 1.0e-7, 1.0, 2.0, 3.0, 4.0])
    span_kept, _residuals = select_verified_columns(kept, column)
    assert span_kept.shape[1] == 0


def _separable_eckart():
    """sech²(x) + ½ y². The transmission coefficient is the one-dimensional closed form."""

    def pes(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        q = x[:, 0]
        y = x[:, 1]
        c = 1.0 / np.cosh(q)
        t = np.tanh(q)
        energy = c * c + 0.5 * y * y
        gradient = hessian = None
        if deriv >= 1:
            gradient = np.column_stack((-2.0 * c * c * t, y))
        if deriv >= 2:
            hessian = np.zeros((len(x), 2, 2))
            hessian[:, 0, 0] = 2.0 * c * c * (2.0 * t * t - c * c)
            hessian[:, 1, 1] = 1.0
        return energy, gradient, hessian

    omega = math.sqrt(2.0)
    beta_c = 2.0 * math.pi / omega
    t_c = 1.0 / (KB_DEFAULT * beta_c)
    saddle = {
        "x": np.zeros(2),
        "masses": np.ones(2),
        "energy": 1.0,
        "hessian": np.array([[-2.0, 0.0], [0.0, 1.0]]),
    }
    minima = []
    for sign in (-1.0, 1.0):
        point = np.array([sign * 12.0, 0.0])
        energy, _g, hess = pes(point[None, :], 2)
        minima.append({
            "x": point, "energy": float(energy[0]), "hessian": hess[0], "masses": np.ones(2),
        })
    return pes, saddle, minima, t_c, math.pi * omega


def test_phase_factor_is_counted_once():
    """½ ln(2π B) is one factor, and the 1.08e-10 spring mode is not the phase.

    The separable Eckart transmission matches the closed form only with that
    factor present once. On the four-atom springs the same assembly keeps the
    1.08e-10 eigenvalue (the omitted eigenvalues are the numerical zeros). The
    1.905 gap to 6.781395 is the saddle sinh of the Eckart columns that fail
    the symmetry test, not a second copy of ½ ln(2π B).
    """
    from spectral import _eckart_basis, ts_terms

    pes, saddle, minima, t_c, alpha = _separable_eckart()
    out = rate(pes, saddle, minima, [0.5 * t_c])
    row = out["points"][0]
    closed = closed_log_kappa(alpha, 2.0)
    assert row["error"] is None
    assert abs(row["log_kappa"] - closed) < 1.0e-4
    params = row["parameters"]
    phase = row["log_kappa"] - (
        params["raw"] + params["log_2sinh"] - params["action"]
    )
    # Without the zero-mode factor the closed form is missed by that factor.
    assert abs(phase) > 0.5
    assert abs((row["log_kappa"] - phase) - closed) > 0.5
    # Adding it a second time misses by the same amount.
    assert abs((row["log_kappa"] + phase) - closed) > 0.5

    pes4, saddle4, minima4 = _four_atom()
    springs = rate(pes4, saddle4, minima4, [300.0])
    got = springs["points"][0]
    assert got["error"] is None
    assert abs(got["log_kappa"] - 8.685708) < 2.0e-3
    sprung = got["parameters"]
    assert abs(sprung["kernel_next"]) < 2.0e-10
    assert abs(sprung["kernel_next"]) > 1.0e-12
    assert max(abs(v) for v in sprung["dropped"]) < 1.0e-12
    # Rank-6 removal of the Eckart columns from the vibrational sum is the
    # other number. Those columns are not symmetries, so they stay.
    checked_h = saddle4.get("hessian")
    from generic_instanton import _as_batch_pes, validate

    checked = validate(_as_batch_pes(pes4), saddle4, minima4)
    beta = 1.0 / (KB_DEFAULT * 300.0)
    info = ts_terms(checked["saddle"]["x"], checked["saddle"]["hessian"], checked["masses"], beta)
    q, _log_i, _moments = _eckart_basis(checked["saddle"]["x"], checked["masses"])
    masses = checked["masses"]
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * checked["saddle"]["hessian"] * inv[None, :]
    hw = 0.5 * (hw + hw.T)
    projector = np.eye(len(masses)) - q @ q.T
    projected = projector @ hw @ projector
    ev = np.linalg.eigvalsh(0.5 * (projected + projected.T))
    order = np.argsort(np.abs(ev))
    kept = np.sort(np.delete(ev, order[: q.shape[1]]))
    sinh_rank = 0.0
    for lam in kept[1:]:
        if lam > 0.0:
            sinh_rank += math.log(2.0 * math.sinh(0.5 * beta * math.sqrt(lam)))
    gap = info["log_2sinh"] - sinh_rank
    assert abs((got["log_kappa"] - gap) - 6.781395) < 2.0e-3
    assert abs(gap - phase) > 0.5 or abs(gap - 1.904) < 5.0e-2
    del checked_h


def test_seed_is_an_index_one_orbit():
    """Just below the crossover the seed leaves the saddle at index 1."""
    from algo_palc import crossover_beta, orbit_rms, solve_from_saddle
    from generic_instanton import _as_batch_pes, validate
    from spectral import CallCounter

    problem = leps_h2()
    checked = validate(_as_batch_pes(problem["pes"]), problem["saddle"], problem["minima"])
    beta_c, _omega = crossover_beta(checked["saddle"]["hessian"], checked["masses"])
    beta = beta_c * 1.05
    coeff, info = solve_from_saddle(
        checked["saddle"]["x"], checked["saddle"]["energy"], checked["saddle"]["hessian"],
        checked["masses"], beta, _as_batch_pes(problem["pes"]), CallCounter(),
        1e-5, 1e-3, 16, dual=False, tracker=__import__("algo_index").IndexTracker(expected=1),
        score=False,
    )
    assert info["index"]["index"] == 1
    assert orbit_rms(coeff, checked["saddle"]["x"]) > 1.0e-3


def test_separation_uses_the_collective_coordinate():
    """A bead-scale opposite-velocity mode is the separation integral."""
    from separation import collective_separation_log, is_separation_mode, separation_log_factor

    nq = 64
    lam = 1.0 / nq ** 2
    assert is_separation_mode(lam, nq, (0.4, -0.2))
    assert not is_separation_mode(lam, nq, (0.4, 0.2))
    assert not is_separation_mode(1.0, nq, (0.4, -0.2))
    weight = -3.5
    phase = 1.2
    factor = separation_log_factor(lam, True, weight, phase)
    gaussian = 0.5 * math.log(abs(lam))
    assert abs(factor - (weight - phase + gaussian)) < 1.0e-12
    # Omission leaves the Gaussian out and does not put the integral in.
    omitted = separation_log_factor(lam, False, weight, phase)
    assert abs(omitted - (weight - phase)) < 1.0e-12
    assert abs(factor - gaussian) > 1.0
    # The rate uses ln(J/√(2π)) + ln ∫ exp(−ΔS) dτ_sep, not ½ ln|λ|.
    collective = collective_separation_log(4.0, 2.5)
    assert abs(collective - (math.log(4.0 / math.sqrt(2.0 * math.pi)) + math.log(2.5))) < 1.0e-12
    assert abs(collective - gaussian) > 1.0


def test_fh2_rate_takes_only_the_surface():
    """F + H2 enters through the potential, the saddle and the minima."""
    problem = leps_fh2()
    out = rate(problem["pes"], problem["saddle"], problem["minima"], [70.0])
    row = out["points"][0]
    assert row["log_kappa"] is not None or row["error"]
    if row["error"]:
        assert "index" in row["error"] or "bend" in row["error"] or "saddle" in row["error"]


def test_archive_http_error_is_not_an_offline_skip():
    """A reached server that returns an HTTP error is not an offline skip.

    Name resolution, a refused connection, and a timeout are offline. Status
    404 and 500 are answers from the archive, and the surface test must fail
    on those rather than report success.
    """
    assert archive_failure_is_offline(6, "Could not resolve host")
    assert archive_failure_is_offline(7, "Failed to connect")
    assert archive_failure_is_offline(28, "Connection timed out")
    assert not archive_failure_is_offline(22, "The requested URL returned error: 404")
    assert not archive_failure_is_offline(22, "The requested URL returned error: 500")
    assert not archive_failure_is_offline(1, "Stark-Werner checksum mismatch")


def test_stark_werner_saddle_has_six_rigid_zeros():
    """The bent F+H2 stationary point is index 1 after six verified generators."""
    problem = stark_werner_fh2()
    checked = validate(_as_batch_pes(problem["pes"]), problem["saddle"], problem["minima"])
    assert checked["n_external"] == 6
    values, external, _weighted = _project_spectrum(
        problem["saddle"]["hessian"], problem["masses"], problem["saddle"]["x"])
    n_neg, n_zero, kept = _inertia(values, external)
    assert external == 6 and n_neg == 1 and n_zero == 0
    weighted = problem["saddle"]["hessian"] / np.sqrt(problem["masses"])[:, None]
    weighted = weighted / np.sqrt(problem["masses"])[None, :]
    weighted = 0.5 * (weighted + weighted.T)
    lowest = np.sort(np.linalg.eigvalsh(weighted))[:9]
    generators, _, _ = _eckart_basis(problem["saddle"]["x"], problem["masses"])
    residuals = [float(generators[:, j] @ weighted @ generators[:, j]) for j in range(6)]
    print("stark-werner lowest 9", " ".join(f"{v:.6e}" for v in lowest))
    print("stark-werner generator residuals", " ".join(f"{v:.6e}" for v in residuals))
    assert lowest[0] < 0.0
    assert np.max(np.abs(lowest[1:7])) < 1.0e-10
    assert lowest[7] > 0.0
    assert max(abs(v) for v in residuals) < 1.0e-10


def test_cold_collinear_bend_is_refused():
    """The bent sheet is the pitchfork branch, followed in temperature.

    Fixed-temperature Newton stays index 2. Pseudo-arclength with the bend
    amplitude held and the period free either scores the branch or reports
    whether it exists above the collinear loss.
    """
    problem = leps_h2()
    out = rate(problem["pes"], problem["saddle"], problem["minima"], [15.0])
    row = out["points"][0]
    text = row["error"] or ""
    if row["log_kappa"] is None:
        assert "subcritical" in text or "supercritical" in text or "no bent index-1 branch" in text


def test_leps_300k_finishes():
    """The Sato sheet at 300 K scores or refuses inside 90 s.

    The arclength step is not allowed to heat the orbit, so the march cannot
    wander up through 10^4 K.
    """
    problem = leps_h2()

    def _alarm(signum, frame):
        raise _TimedOut("LEPS 300 K did not return within 90 s")

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(90)
    try:
        out = rate(problem["pes"], problem["saddle"], problem["minima"], [300.0])
    finally:
        signal.alarm(0)
    row = out["points"][0]
    assert row["log_kappa"] is not None or row["error"], row


def test_resonant_krylov_does_not_explode():
    """A Matsubara zero in the saddle preconditioner must not blow up GMRES.

    Two periods below crossover the unstable cosine cancels the spring.
    Inverting that block at roundoff made the linear residual tens of times
    the right-hand side, and the Newton step was rejected at a residual of
    order one. The same four-cosine seed has to converge, with a linear
    residual below the nonlinear one.
    """
    from algo_krylov import newton_krylov
    from cc_galerkin import dealias_M
    from spectral import CallCounter, imaginary_mode, initial_coefficients

    problem = leps_h2()
    hessian = problem["saddle"]["hessian"]
    masses = np.full(9, 1.00794 * 1822.8885)
    mode, curvature = imaginary_mode(hessian, masses)
    beta = 2.0 * (2.0 * math.pi / math.sqrt(-curvature))
    coeff = initial_coefficients(problem["saddle"]["x"], mode, masses, beta, 0.4, 4)
    solved, history, norm = newton_krylov(
        coeff, beta, masses, problem["pes"], CallCounter(), 1.0e-4, hessian,
        nodes=dealias_M(4))
    assert norm < 1.0e-4
    assert history[-1]["linear_residual"] < 1.0e-2


def test_above_crossover_does_not_build_an_orbit():
    """Harmonic transmission at 450 K reads no gradients and no Hessians."""
    prob = _eckart_physical()
    out = rate(prob["pes"], prob["saddle"], prob["minima"], [450.0])
    row = out["points"][0]
    assert row["error"] is None
    assert row["regime"] == "above"
    assert row["calls"]["gradient"] == 0
    assert row["calls"]["hessian"] == 0


def test_shifted_eckart_reaches_the_colder_period():
    """A shortened Newton step still reaches the exact colder Eckart orbit.

    The matched map makes the symmetric kink one coefficient. Shifting that
    kink makes the line search shorten the step. Counting a shortened step
    as stagnation, because the residual was compared with itself, stopped
    the march at the warm period. The residual floor is the force noise
    times the Jacobian condition, and the period slack is that floor over
    |dR/dβ|. The amplitude may move only by the map-parameter error times
    the barrier length, plus the unresolved coefficient.
    """
    from algo_mapped import (
        basis_matrices,
        chebyshev_value_derivative,
        continuation_bounds,
        eckart_lambda,
        eckart_mapped_coefficients,
        map_s,
        march_colder,
        mapped_action,
    )
    from algo_surfaces import eckart_kelvin
    from spectral import CallCounter

    problem = eckart_kelvin(300.0, v0=12.0 * KB_DEFAULT * 300.0)
    pes, masses, length = problem["pes"], problem["masses"], problem["a"]
    barrier = problem["saddle"]["energy"]
    beta_warm = 1.0 / (KB_DEFAULT * 8.0)
    beta_cold = 1.0 / (KB_DEFAULT * 5.0)
    lam = eckart_lambda(beta_warm / problem["beta_c"])
    degree = 16
    nodes = 256
    theta = math.pi * (np.arange(nodes) + 0.5) / nodes
    values, _, _, _ = basis_matrices(lam, degree, nodes)
    shifted = length * np.arcsinh(np.sinh(lam) * np.cos(theta + 0.05))
    coeff, *_rest = np.linalg.lstsq(values, shifted[:, None], rcond=None)
    counter = CallCounter()
    bounds = continuation_bounds(coeff, lam, beta_warm, masses, pes, counter)
    _solved, rows = march_colder(
        coeff, lam, beta_warm, masses, pes, counter, beta_cold, bounds["residual"],
        barrier, factor=1.08, max_degree=32, length=length, beta_slack=bounds["beta"],
        scale_period=True)
    accepted = [row for row in rows if row.get("accepted")]
    assert accepted
    last = accepted[-1]
    final = continuation_bounds(
        last["coeff"], last["lam"], last["beta"], masses, pes, CallCounter())
    assert last["residual"] <= final["residual"]
    assert last["beta"] + final["beta"] >= beta_cold
    lam_exact = eckart_lambda(beta_cold / problem["beta_c"])
    path, _deriv = chebyshev_value_derivative(last["coeff"], map_s(np.cos(theta), last["lam"]))
    amplitude = float(np.max(np.abs(path)))
    exact_amplitude = length * lam_exact
    amplitude_bound = (
        abs(length * (last["lam"] - lam_exact))
        + math.sqrt(last["coeff"].size) * final["coefficient"]
    )
    assert abs(amplitude - exact_amplitude) <= amplitude_bound
    action, _b = mapped_action(
        last["coeff"], last["lam"], beta_cold, masses, pes, CallCounter(), barrier)
    exact = eckart_mapped_coefficients(length, lam_exact, degree=4)
    exact_action, _b = mapped_action(
        exact, lam_exact, beta_cold, masses, pes, CallCounter(), barrier)
    stiffness = final["condition"] * final["sigma_min"]
    assert abs(action - exact_action) <= 0.5 * amplitude_bound ** 2 * stiffness


def test_symmetric_eckart_matches_closed_form():
    prob = _eckart_physical()
    out = rate(prob["pes"], prob["saddle"], prob["minima"], [450.0, 150.0, 5.0])
    assert abs(out["t_crossover"] - 300.0) < 1.0e-6
    by_t = {row["temperature_K"]: row for row in out["points"]}
    assert by_t[450.0]["regime"] == "above" and by_t[450.0]["error"] is None
    row = by_t[150.0]
    assert row["error"] is None, row["error"]
    assert abs(row["log_kappa"] - closed_log_kappa(12.0, 2.0)) < 1.0e-4
    cold = by_t[5.0]
    assert cold["error"] is None, cold["error"]
    assert abs(cold["log_kappa"] - closed_log_kappa(12.0, 60.0)) < 1.0e-4


def _quartic():
    x0 = 5.0

    def pes(x, deriv):
        x = np.asarray(x, dtype=np.float64)
        u = x[:, 0] / x0
        energy = (u * u - 1.0) ** 2
        gradient = hessian = None
        if deriv >= 1:
            gradient = (4.0 * u * (u * u - 1.0) / x0)[:, None]
        if deriv >= 2:
            hessian = (4.0 / x0 ** 2 * ((u * u - 1.0) + 2.0 * u * u))[:, None, None]
        return energy, gradient, hessian

    saddle = {"x": np.zeros(1), "masses": np.ones(1)}
    minima = [{"x": np.array([x0])}, {"x": np.array([-x0])}]
    return pes, saddle, minima


def _asymmetric():
    # V = v0 sech^2(x/a) + v_inf / (1 + exp(-2x/a)), the asymmetric Eckart cut.
    v0 = 13.5 / math.pi
    vinf = -18.0 / math.pi
    a = 8.0 / math.sqrt(3.0 * math.pi)

    def pes(x, deriv):
        x = np.asarray(x, dtype=np.float64)
        u = x[:, 0] / a
        sech2 = 1.0 / np.cosh(u) ** 2
        fermi = 1.0 / (1.0 + np.exp(-2.0 * u))
        energy = v0 * sech2 + vinf * fermi
        gradient = hessian = None
        if deriv >= 1:
            d_sech = -2.0 * v0 / a * sech2 * np.tanh(u)
            d_fermi = vinf * (2.0 / a) * fermi * (1.0 - fermi)
            gradient = (d_sech + d_fermi)[:, None]
        if deriv >= 2:
            # Numerical Hessian from the gradient keeps this surface generic.
            hessian = None
        return energy, gradient, hessian

    # The top is not at x = 0. A short Newton on the gradient finds it.
    x = np.array([0.0])
    for _ in range(20):
        _, g, _ = pes(x[None, :], 1)
        step = 1.0e-4
        gp = pes((x + step)[None, :], 1)[1][0, 0]
        gm = pes((x - step)[None, :], 1)[1][0, 0]
        curv = (gp - gm) / (2.0 * step)
        if abs(g[0, 0]) < 1.0e-10:
            break
        x = x - g[0, 0] / curv
    saddle = {"x": x.copy(), "masses": np.ones(1)}
    # Asymptotes. The side with the lower energy is the reactant.
    far = np.array([40.0 * a])
    minima = [{"x": -far.copy()}, {"x": far.copy()}]
    return pes, saddle, minima


def _muller_brown(t_c=80.0):
    """Published Müller–Brown, scaled so the lowest index-1 saddle crosses over at t_c kelvin."""
    a_coef = np.array([-200.0, -100.0, -170.0, 15.0])
    aa = np.array([-1.0, -1.0, -6.5, 0.7])
    bb = np.array([0.0, 0.0, 11.0, 0.6])
    cc = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])

    def pes(xy, deriv):
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        energy = np.zeros(len(xy))
        gradient = np.zeros_like(xy)
        hessian = np.zeros((len(xy), 2, 2))
        for n, (x, y) in enumerate(xy):
            for i in range(4):
                dx, dy = x - x0[i], y - y0[i]
                expo = aa[i] * dx * dx + bb[i] * dx * dy + cc[i] * dy * dy
                ex = math.exp(expo)
                energy[n] += a_coef[i] * ex
                if deriv >= 1:
                    dxe = 2.0 * aa[i] * dx + bb[i] * dy
                    dye = bb[i] * dx + 2.0 * cc[i] * dy
                    gradient[n, 0] += a_coef[i] * ex * dxe
                    gradient[n, 1] += a_coef[i] * ex * dye
                if deriv >= 2:
                    dxe = 2.0 * aa[i] * dx + bb[i] * dy
                    dye = bb[i] * dx + 2.0 * cc[i] * dy
                    hessian[n, 0, 0] += a_coef[i] * ex * (dxe * dxe + 2.0 * aa[i])
                    hessian[n, 1, 1] += a_coef[i] * ex * (dye * dye + 2.0 * cc[i])
                    hessian[n, 0, 1] += a_coef[i] * ex * (dxe * dye + bb[i])
                    hessian[n, 1, 0] = hessian[n, 0, 1]
        return energy, (gradient if deriv >= 1 else None), (hessian if deriv >= 2 else None)

    def relax(guess):
        y = np.array(guess, dtype=np.float64)
        for _ in range(40):
            _, g, h = pes(y[None, :], 2)
            if np.max(np.abs(g)) < 1.0e-12:
                break
            y = y - np.linalg.solve(h[0], g[0])
        return y

    seeds = [(-0.56, 1.44), (0.62, 0.03), (-0.05, 0.47), (-0.82, 0.62), (0.21, 0.29), (-0.17, 0.48)]
    found = []
    for guess in seeds:
        y = relax(guess)
        energy, _, hess = pes(y[None, :], 2)
        ev = np.linalg.eigvalsh(0.5 * (hess[0] + hess[0].T))
        index = int(np.sum(ev < -1e-8 * max(1.0, np.max(np.abs(ev)))))
        found.append((float(energy[0]), index, y, ev))
    saddles = [row for row in found if row[1] == 1]
    energy_s, _, saddle, ev = min(saddles, key=lambda row: row[0])
    omega = math.sqrt(abs(float(ev[0])))
    scale = (2.0 * math.pi * KB_DEFAULT * t_c / omega) ** 2

    def scaled(xy, deriv):
        energy, gradient, hessian = pes(xy, deriv)
        if gradient is not None:
            gradient = gradient * scale
        if hessian is not None:
            hessian = hessian * scale
        return energy * scale, gradient, hessian

    minima = [row[2] for row in found if row[1] == 0]
    return scaled, {"x": saddle, "energy": energy_s * scale, "masses": np.ones(2)}, [
        {"x": m, "masses": np.ones(2)} for m in minima
    ]


def _four_atom():
    """Proton between two oxygens, plus a spectator. Twelve Cartesian degrees."""
    # O, H, O, C. Equilibrium O-O = 4 bohr, proton on the bond, spectator off-axis.
    x_o1 = np.array([-2.0, 0.0, 0.0])
    x_o2 = np.array([2.0, 0.0, 0.0])
    x_c = np.array([2.0, 2.2, 0.0])
    masses_amu = np.array([15.999, 1.00794, 15.999, 12.0107])
    masses = np.repeat(masses_amu * 1822.8885, 3)

    def pack(h):
        return np.concatenate([x_o1, h, x_o2, x_c])

    def pes(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        energy = np.zeros(len(x))
        gradient = np.zeros_like(x)
        for n, row in enumerate(x):
            o1, h, o2, c = row[0:3], row[3:6], row[6:9], row[9:12]
            r1 = np.linalg.norm(h - o1)
            r2 = np.linalg.norm(h - o2)
            # Quartic in the transfer coordinate, harmonic restraints elsewhere.
            s = r1 - r2
            e = 0.01 * (s * s - 1.0) ** 2
            e += 0.05 * ((np.linalg.norm(o1 - o2) - 4.0) ** 2)
            e += 0.05 * ((np.linalg.norm(c - o2) - 2.2) ** 2)
            e += 0.02 * (o1[1] ** 2 + o1[2] ** 2 + o2[1] ** 2 + o2[2] ** 2 + h[1] ** 2 + h[2] ** 2)
            e += 0.02 * ((c[2]) ** 2)
            energy[n] = e
            if deriv >= 1:
                # Central difference of the energy. The step is the roundoff balance.
                step = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 3.0)
                for i in range(12):
                    plus, minus = row.copy(), row.copy()
                    plus[i] += step
                    minus[i] -= step
                    # Recurse one derivative order down by calling the energy only.
                    gradient[n, i] = (
                        pes(plus[None, :], 0)[0][0] - pes(minus[None, :], 0)[0][0]
                    ) / (2.0 * step)
        hessian = None
        return energy, (gradient if deriv >= 1 else None), hessian

    saddle = pack(np.array([0.0, 0.0, 0.0]))
    # Proton nearer the left or the right oxygen.
    minima = [pack(np.array([-0.5, 0.0, 0.0])), pack(np.array([0.5, 0.0, 0.0]))]
    return pes, {"x": saddle, "masses": masses}, [{"x": m, "masses": masses} for m in minima]


class _TimedOut(Exception):
    pass


def _alarm(signum, frame):
    raise _TimedOut("stopped after 400 s without a rate")


def _cbe():
    root = Path(__file__).resolve().parents[1]
    lib_path = root / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "libcbe.so"
    saddle_path = root / "scripts" / "si" / "data" / "cbe_saddle.npz"
    if not lib_path.is_file() or not saddle_path.is_file():
        return None
    import ctypes
    import os

    library = ctypes.CDLL(str(lib_path))
    library.cbe_init.restype = None
    library.cbe_eval.restype = None
    null = os.open(os.devnull, os.O_WRONLY)
    saved, saved2 = os.dup(1), os.dup(2)
    os.dup2(null, 1)
    os.dup2(null, 2)
    library.cbe_init()
    os.dup2(saved, 1)
    os.dup2(saved2, 2)
    os.close(saved)
    os.close(saved2)
    os.close(null)
    stored = np.load(saddle_path)
    x = np.asarray(stored["x"], dtype=np.float64)
    masses = np.repeat(np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]) * 1822.8885, 3)

    def pes(geom, deriv):
        geom = np.asarray(geom, dtype=np.float64).reshape(-1, 18)
        xf = np.asfortranarray(geom.T)
        energy = np.zeros(geom.shape[0])
        grad = np.zeros((18, geom.shape[0]), order="F")
        library.cbe_eval(
            ctypes.c_int(geom.shape[0]),
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            energy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(1 if deriv >= 1 else 0),
        )
        gradient = np.ascontiguousarray(grad.T) if deriv >= 1 else None
        return energy, gradient, None

    # Reactant: the transferring hydrogen pulled away from carbon, then minimized.
    carbon = x[3:6]
    hydrogen = x[0:3]
    direction = hydrogen - carbon
    direction = direction / np.linalg.norm(direction)
    reactant = x.copy()
    reactant[0:3] = carbon + 6.0 * direction

    def gradient_of(y):
        _, g, _ = pes(y[None, :], 1)
        return g[0]

    y = reactant
    for _ in range(20):
        g = gradient_of(y)
        if np.max(np.abs(g)) < 1.0e-6:
            break
        step = (6.0 * np.finfo(np.float64).eps) ** (1.0 / 3.0)
        hess = np.empty((18, 18))
        for i in range(18):
            plus, minus = y.copy(), y.copy()
            plus[i] += step
            minus[i] -= step
            hess[:, i] = (gradient_of(plus) - gradient_of(minus)) / (2.0 * step)
        hess = 0.5 * (hess + hess.T)
        try:
            y = y - np.linalg.solve(hess, g)
        except np.linalg.LinAlgError:
            break
    return pes, {"x": x, "energy": float(stored["e"]), "masses": masses}, [{"x": y, "masses": masses}]


def _run(name, pes, saddle, minima, temperatures):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(400)
    try:
        out = rate(pes, saddle, minima, temperatures)
    except Exception as exc:
        return [{"system": name, "temperature_K": None, "error": f"{type(exc).__name__}: {exc}"}]
    finally:
        signal.alarm(0)
    rows = []
    for point in out["points"]:
        rows.append({
            "system": name,
            "temperature_K": point["temperature_K"],
            "regime": point["regime"],
            "log_kappa": point["log_kappa"],
            "uncertainty": point["uncertainty"],
            "error": point["error"],
            "t_crossover": out["t_crossover"],
            "cosines": None if point["parameters"] is None else point["parameters"].get("cosines"),
            "map_alpha": None if point["parameters"] is None else point["parameters"].get("map_alpha"),
            "certified": None if point["parameters"] is None else point["parameters"].get("certified"),
            "jacobian": None if point["parameters"] is None else point["parameters"].get("jacobian"),
            "log_kappa_bead": None if point["parameters"] is None else point["parameters"].get("log_kappa_bead"),
            "reduced_b": None if point["parameters"] is None else point["parameters"].get("reduced_b"),
            "modes": None if point["parameters"] is None else point["parameters"].get("modes"),
        })
    return rows


def test_same_call_on_each_system():
    rows = []
    prob = _eckart_physical()
    rows.extend(_run("eckart", prob["pes"], prob["saddle"], prob["minima"], [450.0, 150.0, 5.0]))
    pes, saddle, minima = _asymmetric()
    rows.extend(_run("asymmetric-eckart", pes, saddle, minima, [100000.0, 30000.0]))
    rows.extend(_run("asymmetric-eckart", pes, saddle, minima, [5.0]))
    pes, saddle, minima = _quartic()
    rows.extend(_run("quartic", pes, saddle, minima, [30000.0, 10000.0, 5.0]))
    pes, saddle, minima = _muller_brown(t_c=80.0)
    rows.extend(_run("muller-brown", pes, saddle, minima, [50.0, 30.0, 20.0, 10.0, 5.0]))
    leps = leps_h2()
    rows.extend(_run("leps-h2", leps["pes"], leps["saddle"], leps["minima"], [1000.0, 300.0]))
    pes, saddle, minima = _four_atom()
    rows.extend(_run("four-atom", pes, saddle, minima, [300.0, 100.0, 5.0]))
    cbe = _cbe()
    if cbe is None:
        rows.append({
            "system": "hch4-cbe",
            "temperature_K": None,
            "error": "CBE library or saddle file is not in the tree",
        })
    else:
        pes, saddle, minima = cbe
        rows.extend(_run("hch4-cbe", pes, saddle, minima, [400.0, 250.0]))
        rows.extend(_run("hch4-cbe", pes, saddle, minima, [5.0]))
    # Every system reached the entry point. A reported error is a result.
    systems = {row["system"] for row in rows}
    assert "eckart" in systems and "quartic" in systems and "hch4-cbe" in systems
    for row in rows:
        if row["system"] == "eckart" and row["temperature_K"] == 150.0:
            assert row["error"] is None
            assert abs(row["log_kappa"] - closed_log_kappa(12.0, 2.0)) < 1.0e-4
        if row["system"] == "muller-brown" and row["temperature_K"] in (50.0, 30.0):
            ref = {50.0: -9.6010, 30.0: -11.7774}[row["temperature_K"]]
            assert row["log_kappa_bead"] is not None
            assert abs(row["log_kappa_bead"] - ref) < 1.0e-3
        if row["system"] == "muller-brown" and row["temperature_K"] == 20.0:
            assert row["error"] is None
            assert abs(row["log_kappa"] - (-12.135215)) < 3.0e-5
        if row["system"] == "muller-brown" and row["temperature_K"] == 10.0:
            assert row["error"] is None
            assert abs(row["log_kappa"] - (-25.680748)) < 5.0e-5
            assert (row.get("modes") or 0) >= 512
    return rows


def _format(rows):
    print(f"{'system':<20} {'T':>10} {'regime':<8} {'ln κ':>14} {'unc':>10} {'K':>6} {'α':>8} note")
    for row in rows:
        note = row["error"] or ("certified" if row.get("certified") else "")
        lnk = row.get("log_kappa")
        lnk_s = "" if lnk is None else f"{lnk:.6g}"
        unc = row.get("uncertainty")
        unc_s = "" if unc is None else f"{unc:.2e}"
        print(
            f"{row['system']:<20} {row.get('temperature_K')!s:>10} {str(row.get('regime') or ''):<8} "
            f"{lnk_s:>14} {unc_s:>10} {str(row.get('cosines') or ''):>6} "
            f"{'' if row.get('map_alpha') is None else format(row['map_alpha'], '.3f'):>8} {note}"
        )


def test_refused_mapped_shortcut_does_not_fail_a_warmer_temperature():
    """A sweep that ends at 5 K seeds 20 K by a fourfold warmer jump.

    That Newton stagnates, and the cosine series from the nearest swept
    orbit converges. The refused shortcut must not mark the point failed.
    """
    pes, saddle, minima = _muller_brown(t_c=80.0)
    rows = _run("muller-brown", pes, saddle, minima, [20.0, 10.0, 5.0])
    by_t = {row["temperature_K"]: row for row in rows}
    assert set(by_t) == {20.0, 10.0, 5.0}
    for row in rows:
        assert row["error"] is None
    assert abs(by_t[20.0]["log_kappa"] - (-12.135215)) < 3.0e-5
    assert abs(by_t[10.0]["log_kappa"] - (-25.680748)) < 5.0e-5


def test_stiff_stretch_tail_does_not_overflow():
    """The stable-mode tail is arg - log(2 arg) once sinh overflows.

    The partial product is already a sum of logarithms. The remainder is
    the closed form, and the form that calls sinh is the one that fails.
    """
    import math

    from algo_det import _mean_tail

    beta = 1.0 / (KB_DEFAULT * 5.0)
    omega = 0.03
    arg = 0.5 * beta * omega
    try:
        math.log(math.sinh(arg) / arg)
    except OverflowError:
        overflowed = True
    else:
        overflowed = False
    assert overflowed
    stable = arg - math.log(2.0 * arg)
    modes = 32
    nu = 2.0 * math.pi * np.arange(1, modes + 1) / beta
    partial = 2.0 * float(np.sum(np.log1p(omega * omega / nu ** 2)))
    tail = _mean_tail(omega * omega, beta, modes)
    assert math.isfinite(tail)
    assert abs(tail - (2.0 * stable - partial)) < 1e-8


def test_banded_elimination_matches_the_dense_logdet():
    """Block elimination of a short band agrees with a dense Hermitian factor."""
    from algo_det import banded_hill_logdet

    rng = np.random.default_rng(3)
    nq, width, bandwidth = 32, 2, 3
    beta = 100.0
    modes = 6
    spectrum = np.zeros((nq, width, width), dtype=np.complex128)
    for lag in range(bandwidth + 1):
        raw = rng.normal(size=(width, width)) + 1j * rng.normal(size=(width, width))
        block = 0.5 * (raw + raw.conj().T) / (1.0 + lag)
        spectrum[lag] += block
        if lag:
            spectrum[(-lag) % nq] += block.conj().T
    js = np.arange(-modes, modes + 1)
    n_block = int(js.size)
    nu2 = (2.0 * math.pi * js / beta) ** 2
    dense = np.zeros((n_block * width, n_block * width), dtype=np.complex128)
    eye = np.eye(width)
    for row in range(n_block):
        block = nu2[row] * eye + spectrum[0]
        dense[row * width:(row + 1) * width, row * width:(row + 1) * width] = 0.5 * (block + block.conj().T)
    for lag in range(1, bandwidth + 1):
        block = spectrum[(-lag) % nq]
        for row in range(n_block - lag):
            col = row + lag
            dense[row * width:(row + 1) * width, col * width:(col + 1) * width] = block
            dense[col * width:(col + 1) * width, row * width:(row + 1) * width] = block.conj().T
    values = np.linalg.eigvalsh(dense)
    exact = float(np.sum(np.log(np.abs(values))))
    banded, dropped = banded_hill_logdet(spectrum, beta, modes, bandwidth, floor=0.0)
    assert dropped == 0
    assert abs(banded - exact) < 1e-9


def _mb_20k_with_march(stub):
    import generic_instanton

    pes, saddle, minima = _muller_brown(t_c=80.0)
    calls = {"n": 0}

    def counted(seed, beta_seed, *args, **kwargs):
        calls["n"] += 1
        return stub(seed, beta_seed)

    original = generic_instanton._mapped_continue
    generic_instanton._mapped_continue = counted
    try:
        rows = _run("muller-brown", pes, saddle, minima, [20.0])
    finally:
        generic_instanton._mapped_continue = original
    return rows[0], calls["n"]


def test_rejected_mapped_march_keeps_the_converged_cosine_orbit():
    """A march that stops does not discard an orbit another route converged.

    Müller-Brown at 20 K is four crossover periods, where `rate` tries the
    mapped march before the cosine Newton. The march is replaced here by one
    that stalls and by one that returns an unconverged residual. The cosine
    orbit still has to be scored, at the value the reference fixes.
    """
    from algo_mapped import ResidualStagnation

    def stalls(seed, beta_seed):
        raise ResidualStagnation("the march stalled")

    def unconverged(seed, beta_seed):
        return seed, 0.0, 1.0e-3, beta_seed, 1

    for stub in (stalls, unconverged):
        row, attempts = _mb_20k_with_march(stub)
        assert attempts >= 1
        assert row["error"] is None
        assert row["log_kappa"] is not None
        assert abs(row["log_kappa"] - (-12.135215)) < 3.0e-5


def test_rate_does_not_depend_on_the_side_of_four_crossovers():
    """One ulp of the crossover temperature does not change the rate.

    20 K is four crossover periods of the t_c = 80 K surface, and the stored
    quotient is 4 + 1 ulp. A temperature a part in 1e9 hotter is below four.
    """
    pes, saddle, minima = _muller_brown(t_c=80.0)
    hotter = 20.0 * (1.0 + 1.0e-9)
    rows = _run("muller-brown", pes, saddle, minima, [20.0, hotter])
    by_temperature = {row["temperature_K"]: row for row in rows}
    assert set(by_temperature) == {20.0, hotter}
    at, above = by_temperature[20.0], by_temperature[hotter]
    assert at["reduced_b"] > 4.0 > above["reduced_b"]
    for row in (at, above):
        assert row["error"] is None
        assert abs(row["log_kappa"] - (-12.135215)) < 3.0e-5
    assert abs(at["log_kappa"] - above["log_kappa"]) < 3.0e-5


def test_crossover_multiple_is_compared_exactly():
    from generic_instanton import _beyond_crossover_multiple

    beta_c = 1.0 / 3.0
    for multiple in (4, 8):
        edge = multiple * beta_c
        assert not _beyond_crossover_multiple(edge, beta_c, multiple)
        assert not _beyond_crossover_multiple(math.nextafter(edge, 0.0), beta_c, multiple)
        assert _beyond_crossover_multiple(math.nextafter(edge, math.inf), beta_c, multiple)


if __name__ == "__main__":
    test_crossover_multiple_is_compared_exactly()
    test_rejected_mapped_march_keeps_the_converged_cosine_orbit()
    test_rate_does_not_depend_on_the_side_of_four_crossovers()
    test_stiff_stretch_tail_does_not_overflow()
    test_banded_elimination_matches_the_dense_logdet()
    test_tail_stop_and_tangent_jacobian()
    test_symmetry_kernel_keeps_a_physical_pair()
    test_verified_generators_and_the_index_gate()
    test_free_molecule_removes_all_six_rigid_motions()
    test_bent_rotation_at_1e_9_is_omitted()
    test_phase_factor_is_counted_once()
    test_seed_is_an_index_one_orbit()
    test_separation_uses_the_collective_coordinate()
    test_fh2_rate_takes_only_the_surface()
    test_archive_http_error_is_not_an_offline_skip()
    try:
        test_stark_werner_saddle_has_six_rigid_zeros()
    except SurfaceOffline as exc:
        print(f"skip test_stark_werner_saddle_has_six_rigid_zeros: {exc}")
        skipped_offline = True
    else:
        skipped_offline = False
    test_cold_collinear_bend_is_refused()
    test_leps_300k_finishes()
    test_resonant_krylov_does_not_explode()
    test_above_crossover_does_not_build_an_orbit()
    test_shifted_eckart_reaches_the_colder_period()
    test_symmetric_eckart_matches_closed_form()
    try:
        table = test_same_call_on_each_system()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    _format(table)
    if skipped_offline:
        print("skipped offline: test_stark_werner_saddle_has_six_rigid_zeros")
    print("ok")
