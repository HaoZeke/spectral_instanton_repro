"""Continuum fluctuation determinant in the cosine basis.

The mass-weighted curvature along a cosine orbit is itself a cosine series.
Gel'fand–Yaglom reads the primed functional determinant of
-d²/dτ² + W(τ) from the monodromy of that series, so the bead spring matrix
is never built. Stochastic Lanczos quadrature on the same Fourier
representation is the check. A bead ladder is used only to test the
late window in which successive drops of log κ fall by four.
"""
import math

import numpy as np

from cc_galerkin import dealias_M, potential_integral
from spectral import kinetic_integrals

def curvature_samples(coeff, beta, masses, pes, counter, nq):
    """Mass-weighted Hessian on nq uniform images of one period. Shape (nq, d, d)."""
    nq = int(nq)
    theta = 2.0 * math.pi * np.arange(nq) / nq
    x = np.cos(theta[:, None] * np.arange(coeff.shape[0])[None, :]) @ coeff
    _, _, hessian = pes(x, 2)
    counter.add(x.shape[0], 2)
    inv = 1.0 / np.sqrt(masses)
    return inv[None, :, None] * hessian * inv[None, None, :]


def _eval_series(spectrum, tau, beta):
    """Trigonometric interpolant of a real series, from its full FFT divided by nq.

    Bins above the Nyquist index are the negative frequencies. Using the bin
    index itself off the sample grid would spin those modes the long way
    around the circle.
    """
    nq = spectrum.shape[0]
    phase = 2.0 * math.pi * (float(tau) % beta) / beta
    freq = np.arange(nq)
    freq[freq > nq / 2.0] -= nq
    waves = np.exp(1j * freq * phase)
    return np.real(np.tensordot(waves, spectrum, axes=(0, 0)))


def _monodromy(wfun, beta, nsteps):
    """Fundamental matrix of y'' = W y and its derivative with respect to a shift of W."""
    sample = wfun(0.0)
    d = sample.shape[0]
    n = 2 * d
    phi = np.eye(n)
    psi = np.zeros((n, n))
    h = beta / nsteps

    def deriv(tau, phi, psi):
        w = wfun(tau)
        q, p = phi[:d], phi[d:]
        phi_dot = np.concatenate([p, w @ q], axis=0)
        qs, ps = psi[:d], psi[d:]
        psi_dot = np.concatenate([ps, w @ qs + q], axis=0)
        return phi_dot, psi_dot

    for i in range(nsteps):
        t = i * h
        k1p, k1s = deriv(t, phi, psi)
        k2p, k2s = deriv(t + 0.5 * h, phi + 0.5 * h * k1p, psi + 0.5 * h * k1s)
        k3p, k3s = deriv(t + 0.5 * h, phi + 0.5 * h * k2p, psi + 0.5 * h * k2s)
        k4p, k4s = deriv(t + h, phi + h * k3p, psi + h * k3s)
        phi = phi + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        psi = psi + (h / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
    return phi, psi


def _det_derivative(monodromy, derivative):
    """log|d(det(M - I))/dε|, stable when the monodromy is larger than 1D.

    Each column replacement is a determinant. The sum is accumulated in log
    space so an 18-by-18 monodromy does not overflow.
    """
    a = monodromy - np.eye(monodromy.shape[0])
    signs = []
    logs = []
    for column in range(a.shape[0]):
        replaced = a.copy()
        replaced[:, column] = derivative[:, column]
        sign, logabs = np.linalg.slogdet(replaced)
        if sign == 0 or not np.isfinite(logabs):
            continue
        signs.append(sign)
        logs.append(logabs)
    if not logs:
        return float("-inf")
    pivot = max(logs)
    total = 0.0
    for sign, logabs in zip(signs, logs):
        total += sign * math.exp(logabs - pivot)
    if total == 0.0:
        return float("-inf")
    return pivot + math.log(abs(total))


def _upsample_curvature(samples, nsteps):
    """Band-limited samples of W on `nsteps` uniform images.

    The Nyquist bin is split so that an even-length transform interpolates
    the samples it came from.
    """
    samples = np.asarray(samples, dtype=np.float64)
    nq = samples.shape[0]
    nsteps = int(nsteps)
    if nsteps == nq:
        return samples
    if nsteps < nq:
        raise ValueError("the curvature grid only refines")
    hat = np.fft.fft(samples, axis=0)
    up = np.zeros((nsteps,) + samples.shape[1:], dtype=np.complex128)
    half = nq // 2
    up[:half] = hat[:half]
    up[-half:] = hat[-half:]
    if nq % 2 == 0:
        up[half] = 0.5 * hat[half]
        up[-half] = 0.5 * hat[half]
    return np.fft.ifft(up, axis=0).real * (nsteps / float(nq))


def _monodromy_on_grid(samples, beta, nsteps):
    """RK4 monodromy of y'' = W y, with W read from the Fourier interpolant.

    The grid holds W at every half step, so the midpoint stage is the
    interpolant and not a frozen sample. One dimension uses scalars: a cold
    kink needs tens of thousands of steps, and a 2-by-2 array per stage
    spends that time in the allocator.
    """
    grid = _upsample_curvature(samples, 2 * int(nsteps))
    nsteps = int(nsteps)
    h = beta / nsteps
    d = samples.shape[1]
    if d == 1:
        w = np.ascontiguousarray(grid[:, 0, 0])

        def field(s, ww):
            q1, p1, qs1, ps1, q2, p2, qs2, ps2 = s
            return np.array([
                p1, ww * q1, ps1, ww * qs1 + q1,
                p2, ww * q2, ps2, ww * qs2 + q2,
            ])

        state = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        for i in range(nsteps):
            w0 = float(w[2 * i])
            wm = float(w[2 * i + 1])
            w1 = float(w[(2 * i + 2) % (2 * nsteps)])
            k1 = field(state, w0)
            k2 = field(state + 0.5 * h * k1, wm)
            k3 = field(state + 0.5 * h * k2, wm)
            k4 = field(state + h * k3, w1)
            state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        phi = np.array([[state[0], state[4]], [state[1], state[5]]])
        psi = np.array([[state[2], state[6]], [state[3], state[7]]])
        return phi, psi

    def field_nd(phi, psi, ww):
        q, p = phi[:d], phi[d:]
        qs, ps = psi[:d], psi[d:]
        return (
            np.concatenate([p, ww @ q], axis=0),
            np.concatenate([ps, ww @ qs + q], axis=0),
        )

    n = 2 * d
    phi = np.eye(n)
    psi = np.zeros((n, n))
    for i in range(nsteps):
        w0 = grid[2 * i]
        wm = grid[2 * i + 1]
        w1 = grid[(2 * i + 2) % (2 * nsteps)]
        k1p, k1s = field_nd(phi, psi, w0)
        k2p, k2s = field_nd(phi + 0.5 * h * k1p, psi + 0.5 * h * k1s, wm)
        k3p, k3s = field_nd(phi + 0.5 * h * k2p, psi + 0.5 * h * k2s, wm)
        k4p, k4s = field_nd(phi + h * k3p, psi + h * k3s, w1)
        phi = phi + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        psi = psi + (h / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
    return phi, psi


def gelfand_yaglom_log_ratio(samples, beta, primed=True, nsteps=128, nsteps_max=131072):
    """Log det of -d² + W relative to the free Laplacian on the circle.

    `samples` are the mass-weighted curvature on a uniform period. With
    `primed`, the phase zero mode is removed by differentiating the monodromy
    determinant with respect to a constant shift of W. That derivative stays
    accurate when a short Runge–Kutta step leaves a complex pair near 1
    instead of a Jordan block. The free comparison is 2 d log β, the zeta
    value of the primed free product.

    The step count doubles until the ratio settles. A cold kink is a narrow
    spike on a long period, and a cap of a thousand steps stops on the
    plateau where every step still misses the spike.
    """
    samples = np.asarray(samples, dtype=np.float64)
    _nq, d, _ = samples.shape
    # A wide matrix at a hundred thousand steps is the molecule, which is
    # scored by the Fourier Hill determinant instead.
    cap = int(nsteps_max) if d == 1 else min(int(nsteps_max), 8192 if d <= 3 else 2048)
    steps = max(int(nsteps), int(samples.shape[0]), 128)
    previous = None
    ratio = None
    distance = None
    while True:
        # On long periods growing solutions can exceed double precision.
        # Reject the propagation at the first nonfinite stage. The molecular
        # estimator can still evaluate the determinant in the Fourier basis.
        try:
            with np.errstate(over="raise", invalid="raise"):
                monodromy, derivative = _monodromy_on_grid(samples, beta, steps)
        except FloatingPointError as exc:
            raise np.linalg.LinAlgError("nonfinite monodromy propagation") from exc
        if not (np.isfinite(monodromy).all() and np.isfinite(derivative).all()):
            raise np.linalg.LinAlgError("nonfinite monodromy propagation")
        distance = float(np.min(np.abs(np.linalg.eigvals(monodromy) - 1.0)))
        if primed:
            value = _det_derivative(monodromy, derivative)
        else:
            _sign, logabs = np.linalg.slogdet(monodromy - np.eye(2 * d))
            value = float(logabs)
        ratio = value - 2.0 * d * math.log(beta)
        # A kink that occupies a few samples looks converged on a coarse
        # Runge–Kutta grid: every step misses the same spike. Require several
        # steps per sample before a small change is allowed to stop the loop.
        resolved = steps >= 4 * int(samples.shape[0])
        if previous is not None and resolved and abs(ratio - previous) <= 1e-6 * (1.0 + abs(ratio)):
            break
        if steps >= cap:
            break
        previous = ratio
        nxt = min(cap, steps * 2)
        if nxt == steps:
            break
        steps = nxt
    return {
        "log_ratio": float(ratio),
        "kernel": 1 if primed else 0,
        "steps": int(steps),
        "kernel_distance": float(distance),
    }


def _matsubara_column(field, modes):
    """Fourier coefficients of one real field, laid out like the Hill matrix."""
    nq, d = field.shape
    hat = np.fft.fft(field, axis=0) / nq
    index = np.arange(-int(modes), int(modes) + 1)
    column = np.empty(d * index.size, dtype=np.complex128)
    for j, mode in enumerate(index):
        column[j * d:(j + 1) * d] = hat[int(mode) % nq]
    return column


def _project_columns(matrix, columns):
    """Hermitian projection of `columns` out of `matrix`."""
    if columns.size == 0:
        return matrix
    # Orthonormalize.
    q, _r = np.linalg.qr(columns)
    keep = np.linalg.norm(columns, axis=0) > 0
    # qr may not drop zero columns; mask by the original rank via SVD.
    _u, sv, _vt = np.linalg.svd(columns, full_matrices=False)
    rank = int(np.sum(sv > sv[0] * max(columns.shape) * np.finfo(float).eps)) if sv.size else 0
    if rank == 0:
        return matrix
    q = _u[:, :rank]
    hq = matrix @ q
    gram = q.conj().T @ hq
    return matrix - hq @ q.conj().T - q @ hq.conj().T + q @ gram @ q.conj().T


def select_verified_columns(matrix, columns, force_last=False):
    """Omit a column when its matched eigenvalue lies under the next kept one.

    A truncated Fourier image of a rigid motion has ||H q|| set by the modes
    the column is missing, which can sit above a soft physical eigenvalue
    even while the eigenvector it overlaps is a numerical zero. The residual
    used here is that matched eigenvalue. The next kept value is the smallest
    |eigenvalue| that no column overlaps, so one kernel zero does not veto
    the others.
    """
    matrix = 0.5 * (matrix + matrix.conj().T)
    if columns.size == 0:
        return np.zeros((matrix.shape[0], 0), dtype=np.complex128), []
    real = np.real(0.5 * (matrix + matrix.conj().T))
    values, vectors = np.linalg.eigh(real)
    matched = []
    usable = []
    residuals = []
    phase_slot = None
    last_col = columns.shape[1] - 1
    for col in range(columns.shape[1]):
        q = columns[:, col]
        nrm = float(np.linalg.norm(q))
        if nrm == 0.0:
            continue
        q = q / nrm
        overlap = np.abs(vectors.T @ q)
        guess = None
        for index in np.argsort(overlap)[::-1]:
            index = int(index)
            if index not in matched and float(overlap[index]) >= 0.5:
                guess = index
                break
        if guess is None:
            continue
        matched.append(guess)
        usable.append(vectors[:, guess])
        residuals.append(abs(float(values[guess])))
        if col == last_col:
            phase_slot = len(usable) - 1
    if not usable:
        return np.zeros((matrix.shape[0], 0), dtype=np.complex128), []
    rest = [
        abs(float(values[i]))
        for i in range(values.size)
        if i not in set(matched)
    ]
    nxt = min(rest) if rest else math.inf
    keep = [i for i, residual in enumerate(residuals) if residual < nxt]
    # The phase column is last. 1/2 ln(2πB) replaces it, so a confident overlap
    # is removed even when that eigenvalue has risen to the soft-mode scale.
    if force_last and phase_slot is not None and phase_slot not in keep:
        keep.append(phase_slot)
    if not keep:
        return np.zeros((matrix.shape[0], 0), dtype=np.complex128), []
    span = np.column_stack([usable[i] for i in keep])
    return span, [residuals[i] for i in keep]


def _rotation_axis(frame, direction):
    """Angular velocity if `direction` is ω × (r − r_cm), else None.

    A translation is the same shift on every atom. Anything else is matched
    to a rigid rotation about the centre of mass.
    """
    nat = frame.size // 3
    disp = direction.reshape(nat, 3)
    if float(np.max(np.abs(disp - disp[0]))) == 0.0:
        return None
    placed = frame.reshape(nat, 3)
    masses_proxy = np.ones(nat)
    com = np.sum(masses_proxy[:, None] * placed, axis=0) / nat
    rel = placed - com
    design = np.zeros((3 * nat, 3))
    rhs = disp.reshape(-1)
    for atom, arm in enumerate(rel):
        x, y, z = arm
        design[3 * atom: 3 * atom + 3] = np.array([
            [0.0, z, -y],
            [-z, 0.0, x],
            [y, -x, 0.0],
        ])
    omega, _residuals, _rank, _sv = np.linalg.lstsq(design, rhs, rcond=None)
    return com, omega


def _moved_gradient(pes, counter, frame, displacement, rotation):
    """Gradient pulled back to the original frame after one rigid motion."""
    nat = frame.size // 3
    placed = frame.reshape(nat, 3)
    if rotation is None:
        moved = placed + displacement.reshape(nat, 3)
        _energy, gradient, _hessian = pes(moved.reshape(1, -1), 1)
        counter.add(1, 1)
        return np.asarray(gradient, dtype=np.float64).reshape(nat, 3)
    com, omega = rotation
    angle = float(np.linalg.norm(omega))
    if angle == 0.0:
        _energy, gradient, _hessian = pes(frame[None, :], 1)
        counter.add(1, 1)
        return np.asarray(gradient, dtype=np.float64).reshape(nat, 3)
    axis = omega / angle
    cos, sin = math.cos(angle), math.sin(angle)
    x, y, z = axis
    mix = 1.0 - cos
    matrix = np.array([
        [cos + x * x * mix, x * y * mix - z * sin, x * z * mix + y * sin],
        [y * x * mix + z * sin, cos + y * y * mix, y * z * mix - x * sin],
        [z * x * mix - y * sin, z * y * mix + x * sin, cos + z * z * mix],
    ])
    moved = (placed - com) @ matrix.T + com
    _energy, gradient, _hessian = pes(moved.reshape(1, -1), 1)
    counter.add(1, 1)
    pulled = np.asarray(gradient, dtype=np.float64).reshape(nat, 3) @ matrix
    return pulled


def gradient_invariant(pes, counter, frame, direction):
    """True when a rigid motion does not move the gradient beyond its own noise.

    Translations are shifts and rotations are finite turns, so a true
    rotation is not confused with the chord of its tangent. Doubling the
    amplitude doubles the pulled-back gradient change when the direction has
    a curvature, and leaves it at the finite-difference floor when the
    potential is invariant. The ladder decides. A constant Rayleigh cutoff
    is not the test.
    """
    frame = np.asarray(frame, dtype=np.float64).reshape(-1)
    direction = np.asarray(direction, dtype=np.float64).reshape(-1)
    if float(np.linalg.norm(direction)) == 0.0:
        return False
    rotation = _rotation_axis(frame, direction)
    _energy, base, _hessian = pes(frame[None, :], 1)
    counter.add(1, 1)
    base = np.asarray(base, dtype=np.float64).reshape(-1)
    scale = max(float(np.linalg.norm(frame)), 1.0)
    smallest = math.sqrt(np.finfo(np.float64).eps) * scale
    amplitudes = [smallest * (2.0 ** k) for k in range(8)]
    change = []
    for amplitude in amplitudes:
        if rotation is None:
            moved = _moved_gradient(pes, counter, frame, amplitude * direction, None)
        else:
            com, omega = rotation
            moved = _moved_gradient(pes, counter, frame, None, (com, amplitude * omega))
        change.append(float(np.linalg.norm(moved.reshape(-1) - base)))
    ratios = []
    for previous, current in zip(change, change[1:]):
        if previous == 0.0:
            continue
        ratios.append(current / previous)
    if not ratios:
        return True
    center = float(np.median(ratios))
    spread = float(max(ratios) - min(ratios))
    linear = spread < abs(center - 1.0) and abs(center - 2.0) <= abs(center - 1.0)
    return not linear


def rigid_motion_columns(frame, masses):
    """Translations and rotations built from the geometry and the masses.

    A translation is the same Cartesian shift of every atom. A rotation is
    ω × (r − r_cm) about a principal axis. The column is mass-weighted.
    An axis with no lever arm, the collinear case, contributes an empty
    column and is absent. Nothing here is a cutoff on a Hessian eigenvalue.
    """
    frame = np.asarray(frame, dtype=np.float64).reshape(-1)
    masses = np.asarray(masses, dtype=np.float64).reshape(-1)
    nat = frame.size // 3
    if nat < 2 or masses.size != frame.size:
        return []
    m_atom = masses.reshape(nat, 3)[:, 0]
    root = np.sqrt(masses)
    placed = frame.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * placed, axis=0) / np.sum(m_atom)
    rel = placed - com
    columns = []
    for axis in range(3):
        cart = np.zeros(frame.size)
        cart[axis::3] = 1.0
        columns.append(("t", axis, cart, cart * root))
    inertia = np.einsum("a,ai,aj->ij", m_atom, rel, rel)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    _values, vectors = np.linalg.eigh(0.5 * (inertia + inertia.T))
    for index in range(3):
        arm = np.cross(vectors[:, index], rel).reshape(-1)
        columns.append(("r", index, arm, arm * root))
    return columns


def invariant_rigid_basis(frame, masses, pes, counter):
    """Mass-weighted rigid motions under which the potential does not change.

    Each geometric column is kept only when the gradient ladder along it is
    the finite-difference noise, not a curvature. The kept columns are
    orthonormalized. A lab spring stays in the vibrational sum.
    """
    kept = []
    for _kind, _index, cart, weighted in rigid_motion_columns(frame, masses):
        if float(np.linalg.norm(weighted)) == 0.0:
            continue
        if gradient_invariant(pes, counter, frame, cart):
            kept.append(weighted)
    if not kept:
        return np.zeros((np.asarray(frame).size, 0))
    packed = np.column_stack(kept)
    left, singular, _right = np.linalg.svd(packed, full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return np.zeros((packed.shape[0], 0))
    rank = int(np.sum(singular > singular[0] * max(packed.shape) * np.finfo(float).eps))
    return left[:, :rank]


def verified_rigid_fields(path, masses, saddle, pes, counter):
    """Mass-weighted rigid fields that leave the potential invariant.

    Translations and rotations are built from the saddle geometry. A column
    is carried onto the orbit only when the gradient ladder says the
    potential does not feel it. A spring-bound direction is not a generator,
    however small its curvature.
    """
    path = np.asarray(path, dtype=np.float64)
    nq, d = path.shape
    masses = np.asarray(masses, dtype=np.float64)
    saddle = np.asarray(saddle, dtype=np.float64).reshape(-1)
    if d < 6 or d % 3 != 0 or saddle.size != d:
        return []
    nat = d // 3
    m_atom = masses.reshape(nat, 3)[:, 0]
    root = np.sqrt(masses)
    kept = []
    for kind, index, cart, _weighted in rigid_motion_columns(saddle, masses):
        if float(np.linalg.norm(cart)) == 0.0:
            continue
        if not gradient_invariant(pes, counter, saddle, cart):
            continue
        kept.append((kind, index, cart))
    fields = []
    placed = saddle.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * placed, axis=0) / np.sum(m_atom)
    rel = placed - com
    inertia = np.einsum("a,ai,aj->ij", m_atom, rel, rel)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    _values, vectors = np.linalg.eigh(0.5 * (inertia + inertia.T))
    for kind, index, cart in kept:
        if kind == "t":
            field = np.broadcast_to(cart, (nq, d)).copy()
        else:
            com_path = np.average(path.reshape(nq, nat, 3), axis=1, weights=m_atom)
            rel_path = path.reshape(nq, nat, 3) - com_path[:, None, :]
            field = np.cross(vectors[:, index], rel_path).reshape(nq, d)
        fields.append(field * root[None, :])
    return fields


def phase_field(coeff, beta, nq):
    """Mass-weighted time derivative of a cosine orbit, on the Hill grid."""
    theta = 2.0 * math.pi * np.arange(nq) / nq
    k = np.arange(coeff.shape[0])
    omega = 2.0 * math.pi / beta
    sin = np.sin(theta[:, None] * k[None, :])
    velocity = sin @ (-(omega * k)[:, None] * coeff)
    return velocity


def _mean_tail(omega2, beta, modes):
    """Remainder of the mean-curvature product past `modes`.

    log(sinh(arg)/arg) is arg − log(2 arg) once arg is large, so a stiff
    stretch whose Matsubara index sits near βω/2π does not overflow the tail.
    """
    omega2 = float(omega2)
    count = int(modes)
    if count < 1 or omega2 == 0.0:
        return 0.0
    nu = 2.0 * math.pi * np.arange(1, count + 1) / float(beta)
    if omega2 > 0.0:
        partial = float(np.sum(np.log1p(omega2 / nu ** 2)))
        arg = 0.5 * float(beta) * math.sqrt(omega2)
        if arg > 20.0:
            full = arg - math.log(2.0 * arg)
        else:
            full = math.log(math.sinh(arg) / arg)
    else:
        partial = float(np.sum(np.log(np.abs(nu ** 2 + omega2)) - np.log(nu ** 2)))
        arg = 0.5 * float(beta) * math.sqrt(-omega2)
        full = math.log(max(abs(math.sin(arg) / arg), 1.0e-300))
    return 2.0 * (full - partial)


def banded_hill_logdet(spectrum, beta, modes, bandwidth, floor=1.0e-10):
    """log|det| of the Fourier Hill matrix by block elimination.

    Blocks are d×d and the coupling is kept out to `bandwidth` Matsubara
    lags. High frequencies are eliminated first, where the pivot is the
    spring. A pivot eigenvalue under `floor` is a kernel zero and is not
    counted. This is a factorization, not a stochastic trace.
    """
    spectrum = np.asarray(spectrum)
    nq, d, _ = spectrum.shape
    js = np.arange(-int(modes), int(modes) + 1)
    n_block = int(js.size)
    band_width = int(min(int(bandwidth), max(n_block - 1, 0)))
    nu2 = (2.0 * math.pi * js / float(beta)) ** 2
    band = np.zeros((n_block, band_width + 1, d, d), dtype=np.complex128)
    eye = np.eye(d, dtype=np.complex128)
    for i in range(n_block):
        band[i, 0] = nu2[i] * eye + spectrum[0]
    for lag in range(1, band_width + 1):
        band[: n_block - lag, lag] = spectrum[(-lag) % nq]
    logdet = 0.0
    dropped = 0
    for i in range(n_block - 1, -1, -1):
        pivot = band[i, 0]
        pivot = 0.5 * (pivot + pivot.conj().T)
        values, vectors = np.linalg.eigh(pivot)
        keep = np.abs(values) > float(floor)
        dropped += int(values.size - int(np.count_nonzero(keep)))
        if not np.any(keep):
            continue
        logdet += float(np.sum(np.log(np.abs(values[keep]))))
        inverse = (vectors[:, keep] * (1.0 / values[keep])) @ vectors[:, keep].conj().T
        width = min(band_width, i)
        if width == 0:
            continue
        lags = np.arange(1, width + 1)
        rows = i - lags
        multipliers = np.matmul(band[rows, lags], inverse)
        for lag_a in range(1, width + 1):
            near = np.arange(1, lag_a + 1)
            partner = np.conjugate(np.swapaxes(band[i - near, near], -1, -2))
            update = np.matmul(multipliers[lag_a - 1], partner)
            band[i - lag_a, lag_a - near] -= update
    return float(logdet), int(dropped)


def _banded_log_ratio(spectrum, beta, modes, bandwidth):
    """Hill log ratio from the banded factor, with the stable mean tail."""
    logdet, _dropped = banded_hill_logdet(spectrum, beta, modes, bandwidth)
    nu = 2.0 * math.pi * np.arange(1, int(modes) + 1) / float(beta)
    d = int(spectrum.shape[1])
    free = d * 2.0 * float(np.sum(np.log(nu ** 2)))
    mean = 0.5 * (spectrum[0] + spectrum[0].conj().T).real
    curvature = np.linalg.eigvalsh(0.5 * (mean + mean.T))
    tail = float(sum(_mean_tail(float(omega2), beta, modes) for omega2 in curvature))
    return float(logdet - free + tail)


def _coupling_bandwidth(spectrum):
    """Smallest lag whose omitted Fourier power is under 1e-8 of the total."""
    nq = int(spectrum.shape[0])
    power = np.array([
        float(np.sum(np.abs(spectrum[n]) ** 2)) for n in range(1, nq // 2)
    ])
    total = float(power.sum()) + 1.0e-30
    kept = 0.0
    bandwidth = 4
    for n, value in enumerate(power, 1):
        kept += float(value)
        bandwidth = n
        if total - kept <= 1.0e-8 * total or n >= 128:
            break
    return int(max(4, bandwidth))


def fourier_log_ratio(samples, beta, modes, n_remove, generators=None):
    """Primed log det of the Fourier Hill matrix, with the sinh tail of the mean.

    `generators` are mass-weighted fields, shape (n_gen, nq, d). Each one is
    omitted only when its Matsubara residual lies below the next kept
    eigenvalue. The verified span is projected out before the floor test.
    `n_remove` is the upper bound when generators are supplied, and the
    exact count otherwise.
    """
    samples = np.asarray(samples, dtype=np.float64)
    nq, d, _ = samples.shape
    spectrum = np.fft.fft(samples, axis=0) / nq
    modes = int(modes)
    index = np.arange(-modes, modes + 1)
    lag = index[:, None] - index[None, :]
    # Blocks are ordered by Matsubara index, and inside a block by the coordinate.
    n = d * index.size
    matrix = np.zeros((n, n), dtype=np.complex128)
    nu2 = (2.0 * math.pi * index / beta) ** 2
    for j, j_mode in enumerate(index):
        js = slice(j * d, (j + 1) * d)
        matrix[js, js] += nu2[j] * np.eye(d)
        for k in range(index.size):
            ks = slice(k * d, (k + 1) * d)
            matrix[js, ks] += spectrum[int(lag[j, k]) % nq]
    matrix = 0.5 * (matrix + matrix.conj().T)
    if generators is not None and len(generators):
        columns = np.column_stack([
            _matsubara_column(np.asarray(field, dtype=np.float64), modes) for field in generators
        ])
        # Upper bound: do not offer more columns than `n_remove`.
        if columns.shape[1] > int(n_remove):
            columns = columns[:, : int(n_remove)]
        span, _residuals = select_verified_columns(matrix, columns, force_last=True)
        matrix = _project_columns(matrix, span)
        n_remove = int(span.shape[1]) if span.ndim == 2 else 0
    matrix = np.real(0.5 * (matrix + matrix.conj().T))
    eigenvalues = np.linalg.eigvalsh(matrix)
    order = np.argsort(np.abs(eigenvalues))
    n_remove = int(n_remove)
    dropped = eigenvalues[order[:n_remove]]
    nxt = float(eigenvalues[order[n_remove]]) if n_remove < eigenvalues.size else None
    kept = np.delete(eigenvalues, order[:n_remove])
    logdet = float(np.sum(np.log(np.abs(kept))))
    nu = 2.0 * math.pi * np.arange(1, modes + 1) / beta
    free = d * 2.0 * float(np.sum(np.log(nu ** 2)))
    mean = 0.5 * (spectrum[0].real + spectrum[0].real.T)
    curvature = np.linalg.eigvalsh(mean)
    tail = float(sum(_mean_tail(float(omega2), beta, modes) for omega2 in curvature))
    return {
        "log_ratio": logdet - free + tail,
        "dropped": [float(v) for v in dropped],
        "next": None if nxt is None else float(nxt),
        "scale": float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0,
        "matrix": matrix,
    }


def _lanczos_log_quadratic(matvec, probe, steps):
    """probe^T log|A| probe by Gauss quadrature on the Lanczos tridiagonal."""
    norm = np.linalg.norm(probe)
    if norm == 0.0:
        return 0.0
    q = probe / norm
    q_prev = np.zeros_like(probe)
    alpha = []
    beta = []
    seen = np.zeros((steps, probe.size))
    for j in range(steps):
        seen[j] = q
        v = matvec(q)
        a = float(np.dot(q, v))
        v = v - a * q - (beta[-1] * q_prev if beta else 0.0)
        # Full reorthogonalization keeps a short indefinite run from losing the basis.
        v = v - seen[: j + 1].T @ (seen[: j + 1] @ v)
        b = float(np.linalg.norm(v))
        alpha.append(a)
        if b <= 1e-14 * (1.0 + abs(a)) or j == steps - 1:
            break
        beta.append(b)
        q_prev = q
        q = v / b
    length = len(alpha)
    tri = np.diag(alpha)
    if length > 1:
        off = np.array(beta[: length - 1])
        tri += np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(tri)
    quad = float(np.sum(evecs[0, :] ** 2 * np.log(np.abs(evals))))
    return norm ** 2 * quad


def stochastic_lanczos_logdet(matrix, kernel, probes, steps, seed):
    """Hutchinson estimate of log|det| after the kernel direction is moved to 1.

    The returned standard error is the usual error of the probe mean. With a
    Lanczos run as long as the matrix the quadratic forms are exact and the
    error is only the probe noise.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    n = matrix.shape[0]
    kernel = np.asarray(kernel, dtype=np.float64)
    kernel = kernel / np.linalg.norm(kernel)
    rayleigh = float(kernel @ matrix @ kernel)
    shift = 1.0 - rayleigh

    def matvec(vector):
        return matrix @ vector + shift * float(np.dot(kernel, vector)) * kernel

    rng = np.random.default_rng(seed)
    values = np.empty(probes)
    for i in range(probes):
        probe = rng.choice(np.array([-1.0, 1.0]), size=n)
        values[i] = _lanczos_log_quadratic(matvec, probe, steps)
    mean = float(np.mean(values))
    error = float(np.std(values, ddof=1) / math.sqrt(probes)) if probes > 1 else 0.0
    return {"logdet": mean, "standard_error": error, "probes": int(probes), "steps": int(steps)}


def log_kappa(coeff, beta, masses, pes, counter, e_ts, nq=None, n_remove=1):
    """Instanton tunneling factor from the action and the continuum determinant."""
    if nq is None:
        nq = max(64, 2 * dealias_M(coeff.shape[0]))
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    action = potential_integral(coeff, beta, pes, counter, e_ts, dealias_M(coeff.shape[0])) + kinetic
    samples = curvature_samples(coeff, beta, masses, pes, counter, nq)
    gy = gelfand_yaglom_log_ratio(samples, beta, primed=True)
    d = coeff.shape[1]
    raw = -0.5 * gy["log_ratio"] - (d - n_remove) * math.log(beta)
    phase = 0.5 * math.log(2.0 * math.pi * b_int) if b_int > 0.0 else -math.inf
    logk = raw + phase - action
    kappa = math.exp(logk) if logk < 700.0 else math.inf
    return {
        "log_kappa": float(logk),
        "kappa": float(kappa),
        "action": float(action),
        "b_int": float(b_int),
        "log_ratio": gy["log_ratio"],
        "kernel": gy["kernel"],
        "samples": samples,
    }


class SymmetryKernelError(RuntimeError):
    """The Hill omission does not match the symmetry kernel.

    A dropped eigenvalue that is not a numerical zero is a physical mode.
    A kept eigenvalue below the same floor is a near-bifurcation and has to
    be continued, not deleted.
    """

    def __init__(self, message, dropped, nxt, floor):
        super().__init__(message)
        self.dropped = [float(v) for v in dropped]
        self.next = None if nxt is None else float(nxt)
        self.floor = float(floor)


def symmetry_kernel(eigenvalues, n_kernel, beta):
    """Drop `n_kernel` eigenvalues only when each is a numerical zero.

    `n_kernel` is the phase mode plus the invariances of the potential.
    The floor is 1e-3 of the first Matsubara spring (2π/β)². A dropped
    eigenvalue has to lie under that floor. A kept eigenvalue under the
    same floor is a near-bifurcation and is not deleted. The comparison is
    with this floor, not with a ratio of two eigenvalues.
    """
    ev = np.asarray(eigenvalues, dtype=np.float64).reshape(-1)
    n_kernel = int(n_kernel)
    floor = 1.0e-3 * (2.0 * math.pi / max(float(beta), 1.0e-30)) ** 2
    order = np.argsort(np.abs(ev))
    if n_kernel < 0 or n_kernel > ev.size:
        raise SymmetryKernelError(
            f"kernel count {n_kernel} does not fit a spectrum of length {ev.size}",
            [], None, floor)
    dropped = ev[order[:n_kernel]]
    nxt = float(ev[order[n_kernel]]) if n_kernel < ev.size else None
    if n_kernel and float(np.max(np.abs(dropped))) > floor:
        raise SymmetryKernelError(
            f"a symmetry-kernel eigenvalue is not a numerical zero; floor {floor:.3e}, next {nxt}, dropped {np.array2string(dropped, precision=3)}",
            dropped, nxt, floor)
    if nxt is not None and abs(nxt) <= floor:
        raise SymmetryKernelError(
            f"kept eigenvalue {nxt:.3e} is below the kernel floor {floor:.3e}; near-bifurcation, not a mode to drop",
            dropped, nxt, floor)
    return dropped, floor


def project_rigid_frames(samples, path, masses):
    """Remove translations and rotations from each mass-weighted Hessian.

    gy-cold-fp projects these six directions out of W before the Floquet
    product. Dropping seven eigenvalues of the unprojected operator is not
    the same subtraction when a soft vibration sits near the rigid kernel.
    """
    from spectral import _eckart_basis

    samples = np.asarray(samples, dtype=np.float64)
    out = np.array(samples, copy=True)
    nq, d, _ = samples.shape
    if d < 6 or d % 3 != 0:
        return out
    eye = np.eye(d)
    for t in range(nq):
        q, _log_i, _ev = _eckart_basis(path[t], masses)
        if q.size == 0:
            continue
        projector = q @ q.T
        complement = eye - projector
        out[t] = complement @ samples[t] @ complement
    return out


def _hill_log_ratio(samples, beta, n_remove, generators=None):
    """Fourier Hill log det with the coupling and third-order tails.

    The window doubles while the matrix fits. Each window is kept, and the
    1/M² Richardson step of the last doubling is returned beside the finest
    value. The molecule rate uses this in place of the monodromy.
    """
    from hill import (
        coupling_logdet_tail,
        logdet_tolerance,
        matsubara_j_cut,
        third_order_logdet_tail,
        vertex_shell,
    )

    samples = np.asarray(samples, dtype=np.float64)
    nq, d, _ = samples.shape
    w_hat = np.fft.fft(samples, axis=0) / nq
    mean = 0.5 * (w_hat[0].real + w_hat[0].real.T)
    omega, rot = np.linalg.eigh(mean)
    power = 0.0
    for n in range(1, nq // 2):
        power += float(np.sum(np.abs(w_hat[n]) ** 2))
    j_cut = matsubara_j_cut(beta, power, logdet_tolerance())
    _norms, v_nmax, _rel = vertex_shell(w_hat)
    rows = []
    modes = 4
    floor = 1.0e-3 * (2.0 * math.pi / max(float(beta), 1.0e-30)) ** 2
    while d * (2 * modes + 1) <= 8000 and 2 * modes < nq:
        base = fourier_log_ratio(samples, beta, modes, n_remove, generators)
        coupling = coupling_logdet_tail(
            w_hat, omega, rot, beta, modes, nmax=min(v_nmax, 48), j_cut=min(j_cut, 8 * modes))
        third = third_order_logdet_tail(
            w_hat, omega, rot, beta, modes, nmax=min(v_nmax, 32), j_cut=min(j_cut, 8 * modes))
        log_ratio = float(base["log_ratio"] + coupling + third)
        rows.append({
            "log_ratio": log_ratio,
            "modes": int(modes),
            "coupling": float(coupling),
            "third": float(third),
            "dropped": [float(v) for v in base["dropped"]],
            "next": base["next"],
            "scale": base["scale"],
        })
        dropped_max = max((abs(v) for v in base["dropped"]), default=0.0)
        nxt = base["next"]
        if generators is not None and len(base["dropped"]) > 0:
            # The matched kernel is already out. A soft kept eigenvalue is a
            # physical mode, not a reason to drop it or to refuse.
            kernel_ok = True
        else:
            kernel_ok = dropped_max <= floor and (nxt is None or abs(nxt) > floor)
        # A tenth of the 1e-4 rate bar. Coarser windows of a cold kink still
        # move in the fifth digit, and the window that has stopped is the one
        # the rate reports.
        settled = len(rows) >= 2 and abs(log_ratio - rows[-2]["log_ratio"]) <= 1.0e-5
        # A window that has settled the determinant but still holds a
        # would-be kernel eigenvalue above the floor has not resolved the
        # symmetry zero. Keep doubling until it does, or the matrix cap.
        if kernel_ok and settled:
            break
        modes *= 2
    # A stiff stretch still moves the determinant until ν_n² passes ω²,
    # near n ≈ βω/2π. The shell past the dense window is a block-banded
    # factorisation. The doubling step is that factor at 2M minus the same
    # factor at M, added to the projected window, so the kernel is not
    # counted twice and no stochastic trace is used.
    if (
        rows
        and len(rows) >= 2
        and abs(rows[-1]["log_ratio"] - rows[-2]["log_ratio"]) > 2.0e-3
        and 4 * rows[-1]["modes"] < nq
    ):
        bandwidth = _coupling_bandwidth(w_hat)
        modes = int(rows[-1]["modes"])
        previous = _banded_log_ratio(w_hat, beta, modes, bandwidth)
        anchor = float(rows[-1]["log_ratio"])
        while modes < 4096 and 4 * modes < nq:
            modes *= 2
            current = _banded_log_ratio(w_hat, beta, modes, bandwidth)
            anchor = anchor + (current - previous)
            previous = current
            rows.append({
                "log_ratio": float(anchor),
                "modes": int(modes),
                "coupling": 0.0,
                "third": 0.0,
                "dropped": list(rows[-1]["dropped"]),
                "next": rows[-1]["next"],
                "scale": rows[-1]["scale"],
            })
            if abs(rows[-1]["log_ratio"] - rows[-2]["log_ratio"]) <= 2.0e-3:
                break
    finest = rows[-1]
    if len(rows) >= 2:
        coarse = rows[-2]["log_ratio"]
        richardson = (4.0 * finest["log_ratio"] - coarse) / 3.0
    else:
        richardson = finest["log_ratio"]
    finest = dict(finest)
    finest["richardson"] = float(richardson)
    finest["sequence"] = rows
    finest["dropped"] = list(rows[-1]["dropped"])
    finest["next"] = rows[-1]["next"]
    # Intermediate windows are too small to hold every rigid zero. The
    # symmetry check is the window the rate actually uses.
    if generators is None:
        _checked, floor = symmetry_kernel(
            np.concatenate([rows[-1]["dropped"], [rows[-1]["next"]]])
            if rows[-1]["next"] is not None else rows[-1]["dropped"],
            len(rows[-1]["dropped"]),
            beta,
        )
    finest["kernel_floor"] = float(floor)
    return finest


def molecule_log_kappa(coeff, beta, masses, pes, counter, e_ts, x_ts, h_ts, nq=None):
    """Instanton log κ of a nonlinear molecule.

    The fluctuation ratio drops the phase mode and the rigid invariances.
    What remains is compared with the saddle's stable vibrations,
    `Σ ln(2 sinh(β ω/2))`, and with the change in the rotational
    inertia along the orbit. The action is the excess over the barrier top.
    Without the vibration sum the ratio is large and negative and the
    tunneling factor comes out with the wrong sign.
    """
    from spectral import _eckart_basis, _inertia, cosine_path, ts_terms

    if nq is None:
        nq = max(256, 8 * coeff.shape[0])
    nq = int(nq)
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    action = potential_integral(coeff, beta, pes, counter, e_ts, dealias_M(coeff.shape[0])) + kinetic
    info = ts_terms(x_ts, h_ts, masses, beta)
    d = coeff.shape[1]
    # Only a rigid motion the potential does not feel is removed. The Hill
    # step still asks that its matched eigenvalue sit below the next one.
    phase_prefactor = 0.5 * math.log(2.0 * math.pi * b_int) if b_int > 0.0 else -math.inf
    nat = d // 3
    m_atom = np.asarray(masses, dtype=np.float64).reshape(nat, 3)[:, 0]
    _q, log_i_ts, _ev = _eckart_basis(x_ts, masses)
    # The Hill raw is the only nq-dependent piece of the assembly besides the
    # rotational Jacobian. 256, 512 and 1024 images are the ladder; the rate
    # keeps the first grid that has stopped moving by 1e-4.
    nq_use = max(int(nq), 16384)
    samples = curvature_samples(coeff, beta, masses, pes, counter, nq_use)
    theta = 2.0 * math.pi * np.arange(nq_use) / nq_use
    orbit = np.cos(theta[:, None] * np.arange(coeff.shape[0])[None, :]) @ coeff
    rigid = verified_rigid_fields(orbit, masses, x_ts, pes, counter)
    tangent = phase_field(coeff, beta, nq_use) * np.sqrt(masses)[None, :]
    generators = rigid + [tangent]
    upper = len(generators)
    hill = _hill_log_ratio(samples, beta, upper, generators)
    n_remove = len(hill["dropped"])
    shift = (d - n_remove) * math.log(beta)
    tau = np.arange(nq_use) * beta / nq_use
    path, _vel = cosine_path(coeff, beta, tau)
    i_avg = np.zeros((3, 3))
    for frame in path:
        i_avg += _inertia(frame, m_atom)
    i_avg /= float(nq_use)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    raw = -0.5 * hill["log_ratio"] - shift
    # The phase column is already omitted by its overlap with the velocity.
    # A second exchange against the unprojected spectrum puts that mode back.
    phase_meta = {"swapped": False, "overlap": 1.0, "eigenvalue": None}
    common = phase_prefactor + log_rot + info["log_2sinh"] - action
    logk = raw + common

    def _sequence(block, shift=shift, common=common):
        out = []
        for row in block["sequence"]:
            raw_m = -0.5 * row["log_ratio"] - shift
            out.append({
                "modes": row["modes"],
                "raw": raw_m,
                "log_kappa": raw_m + common,
                "coupling": row["coupling"],
                "third": row["third"],
            })
        return out

    return {
        "log_kappa": float(logk),
        "action": float(action),
        "b_int": float(b_int),
        "phase": float(phase_prefactor),
        "raw": float(raw),
        "dropped": [float(v) for v in hill["dropped"]],
        "next": None if hill.get("next") is None else float(hill["next"]),
        "kernel_floor": None if hill.get("kernel_floor") is None else float(hill["kernel_floor"]),
        "log_rot": float(log_rot),
        "log_2sinh": float(info["log_2sinh"]),
        "modes": int(hill["modes"]),
        "n_remove": int(n_remove),
        "phase_overlap": float(phase_meta.get("overlap") or 0.0),
        "phase_swapped": bool(phase_meta.get("swapped")),
        "richardson": float(-0.5 * hill["richardson"] - shift + common),
        "sequence": _sequence(hill),
    }


def _cosine_coefficients(displacement, beta, modes):
    """Cosine/sine coefficients matching `_real_hill_matrix`."""
    series = np.asarray(displacement, dtype=np.float64)
    nq, dof = series.shape
    tau = np.arange(nq) * (float(beta) / nq)
    out = np.zeros((2 * int(modes) + 1, dof))
    out[0] = math.sqrt(beta) * series.mean(axis=0)
    for k in range(1, int(modes) + 1):
        ang = 2.0 * math.pi * k * tau / float(beta)
        out[2 * k - 1] = math.sqrt(2.0 * beta) * np.mean(series * np.cos(ang)[:, None], axis=0)
        out[2 * k] = math.sqrt(2.0 * beta) * np.mean(series * np.sin(ang)[:, None], axis=0)
    flat = out.reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0.0:
        return flat
    return flat / norm


def phase_by_overlap(raw, samples, beta, modes, velocity, masses, n_remove):
    """Remove the phase eigenvalue by its overlap with the orbit velocity.

    A size floor can drop a physical mode and keep the truncation residual of
    the phase. The velocity names the phase. No eigenvalue magnitude is a
    cutoff. Returns the corrected raw and whether a physical eigenvalue was
    put back.
    """
    from hill import _real_hill_matrix

    samples = np.asarray(samples, dtype=np.float64)
    modes = int(modes)
    n_remove = int(n_remove)
    if modes < 2 or 2 * modes >= samples.shape[0] or n_remove < 1:
        return float(raw), {"swapped": False, "overlap": 0.0, "eigenvalue": None}
    hat = np.fft.fft(samples, axis=0) / samples.shape[0]
    matrix = _real_hill_matrix(hat, beta, modes, 2 * modes)
    eigenvalues, vectors = np.linalg.eigh(matrix)
    weighted = np.asarray(velocity, dtype=np.float64) * np.sqrt(np.asarray(masses, dtype=np.float64))
    coeff = _cosine_coefficients(weighted, beta, modes)
    if coeff.shape[0] != vectors.shape[0]:
        return float(raw), {"swapped": False, "overlap": 0.0, "eigenvalue": None}
    overlap = np.abs(vectors.T @ coeff)
    phase = int(np.argmax(overlap))
    ov = float(overlap[phase])
    lam = float(eigenvalues[phase])
    order = np.argsort(np.abs(eigenvalues))[:n_remove]
    if phase in set(order.tolist()) or ov < 0.5:
        return float(raw), {"swapped": False, "overlap": ov, "eigenvalue": lam}
    lam_wrong = float(eigenvalues[order[-1]])
    if lam_wrong == 0.0 or lam == 0.0:
        return float(raw), {"swapped": False, "overlap": ov, "eigenvalue": lam}
    kept = [
        abs(float(eigenvalues[i]))
        for i in range(eigenvalues.size)
        if i not in set(order.tolist()) and i != phase
    ]
    next_phys = min(kept) if kept else math.inf
    # Two numerical zeros must not be exchanged: that inserts a roundoff
    # eigenvalue into the product. A swap is the case where the dropped
    # value is a physical mode and the velocity names a different one.
    if abs(lam_wrong) < 1.0e-2 * next_phys:
        return float(raw), {"swapped": False, "overlap": ov, "eigenvalue": lam}
    corrected = float(raw) - 0.5 * math.log(abs(lam_wrong)) + 0.5 * math.log(abs(lam))
    return corrected, {"swapped": True, "overlap": ov, "eigenvalue": lam}


def hill_assembly(coeff, beta, masses, pes, counter, e_ts, h_ts, n_external=0):
    """Instanton assembly for any dimension above one.

    The Hill determinant omits the phase mode and `n_external` rigid motions,
    and only when each of those eigenvalues is a numerical zero. The phase
    is ½ ln(2π B). Stable saddle frequencies that are not rigid enter once
    as Σ ln 2 sinh(βω/2). The action is measured from the saddle.
    """
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    action = potential_integral(coeff, beta, pes, counter, e_ts, dealias_M(coeff.shape[0])) + kinetic
    nq = max(2048, 4 * coeff.shape[0])
    samples = curvature_samples(coeff, beta, masses, pes, counter, nq)
    d = coeff.shape[1]
    tangent = phase_field(coeff, beta, nq) * np.sqrt(np.asarray(masses, dtype=np.float64))[None, :]
    upper = 1 + int(n_external)
    hill = _hill_log_ratio(samples, beta, upper, [tangent])
    n_remove = len(hill["dropped"])
    raw = -0.5 * hill["log_ratio"] - (d - n_remove) * math.log(beta)
    # The phase column is already the last generator and is omitted by overlap.
    phase = 0.5 * math.log(2.0 * math.pi * b_int) if b_int > 0.0 else -math.inf
    log_sinh = 0.0
    if h_ts is not None:
        inv = 1.0 / np.sqrt(np.asarray(masses, dtype=np.float64))
        hw = inv[:, None] * np.asarray(h_ts, dtype=np.float64) * inv[None, :]
        ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
        order = np.argsort(np.abs(ev))
        vib = np.delete(ev, order[: int(n_external)])
        vib = np.sort(vib)
        for lam in vib[1:]:
            if lam > 0.0:
                log_sinh += math.log(2.0 * math.sinh(0.5 * beta * math.sqrt(lam)))
    logk = raw + phase + log_sinh - action
    return {
        "log_kappa": float(logk),
        "action": float(action),
        "b_int": float(b_int),
        "phase": float(phase),
        "raw": float(raw),
        "log_2sinh": float(log_sinh),
        "modes": int(hill["modes"]),
        "n_remove": int(n_remove),
        "dropped": [float(v) for v in hill["dropped"]],
        "next": None if hill.get("next") is None else float(hill["next"]),
        "kernel_floor": None if hill.get("kernel_floor") is None else float(hill["kernel_floor"]),
    }


def kernel_sample(coeff, lam, beta, masses, pes, counter, n_remove):
    """Dropped eigenvalues of one mapped orbit, ordered by increasing magnitude."""
    from algo_mapped import mapped_curvature

    nq = max(256, 8 * int(coeff.shape[0]))
    samples = mapped_curvature(coeff, lam, beta, masses, pes, counter, nq)
    modes = min(48, max(8, nq // 8))
    base = fourier_log_ratio(samples, beta, modes, n_remove)
    dropped = np.array(sorted(base["dropped"], key=lambda v: abs(v)), dtype=np.float64)
    return {
        "dropped": dropped,
        "next": base["next"],
        "scale": float(base["scale"]),
        "degree": int(coeff.shape[0]),
    }


def eigenvalues_stable(previous, current, scale_prev=0.0, scale_cur=0.0):
    """Successive omitted eigenvalues agree, on their own scale.

    Agreement is a fraction of the larger of the two values, or a fraction
    of this matrix's own scale when both are roundoff. Nothing outside the
    spectrum is consulted.
    """
    previous = np.atleast_1d(np.asarray(previous, dtype=np.float64))
    current = np.atleast_1d(np.asarray(current, dtype=np.float64))
    if previous.size == 0 or previous.size != current.size:
        return False
    delta = np.abs(previous - current)
    own = np.maximum(np.abs(previous), np.abs(current))
    scale = max(float(scale_prev), float(scale_cur), 1.0e-30)
    return bool(np.all((delta <= 0.05 * np.maximum(own, 1.0e-30)) | (delta <= 1.0e-8 * scale)))


def _dropped_stable(previous, current):
    """Two refinements agree when each omitted eigenvalue has stopped moving."""
    if previous is None:
        return False
    return eigenvalues_stable(
        previous["dropped"], current["dropped"], previous["scale"], current["scale"])


def resolve_mapped_kernel(coeff, lam, beta, masses, pes, counter, e_ts, n_remove):
    """Enrich until the omitted eigenvalues are stable under refinement.

    The series stops when one more Chebyshev block does not move the dropped
    set, or when Newton can no longer converge a longer series. The kernel
    floor is applied only after that, by the caller.
    """
    from algo_mapped import ResidualStagnation, _enrich, newton_mapped

    coeff = np.array(coeff, dtype=np.float64, copy=True)
    lam = float(lam)
    current = kernel_sample(coeff, lam, beta, masses, pes, counter, n_remove)
    history = [current]
    for _ in range(8):
        if coeff.shape[0] >= 40:
            break
        grown = _enrich(coeff, lam, beta, masses)
        try:
            solved, _hist, norm = newton_mapped(
                grown, lam, beta, masses, pes, counter, 1.0e-8, e_ts,
                max_degree=int(grown.shape[0]), tracker=None)
        except ResidualStagnation:
            break
        if norm > 1.0e-6:
            break
        refined = kernel_sample(solved, lam, beta, masses, pes, counter, n_remove)
        history.append(refined)
        coeff = solved
        if _dropped_stable(current, refined):
            current = refined
            break
        current = refined
    coeff.flags.writeable = True
    return coeff, lam, history


def mapped_hill_assembly(coeff, lam, beta, masses, pes, counter, e_ts, h_ts, n_external=0):
    """The same Hill assembly on a stationary sinh-mapped orbit.

    The samples are the mass-weighted Hessian of the mapped path. The kernel
    check is unchanged: the phase mode and `n_external` rigid eigenvalues
    are omitted only when each is a numerical zero.
    """
    from algo_mapped import mapped_action, mapped_curvature

    upper = 1 + int(n_external)
    coeff, lam, history = resolve_mapped_kernel(
        coeff, lam, beta, masses, pes, counter, e_ts, upper)
    action, b_int = mapped_action(coeff, lam, beta, masses, pes, counter, e_ts)
    # 512 Matsubara modes need a grid longer than 1024 images.
    nq = max(2048, 8 * coeff.shape[0])
    samples = mapped_curvature(coeff, lam, beta, masses, pes, counter, nq)
    from algo_mapped import mapped_phase_field

    tangent = mapped_phase_field(coeff, lam, beta, nq)
    tangent = tangent * np.sqrt(np.asarray(masses, dtype=np.float64))[None, :]
    d = coeff.shape[1]
    try:
        hill = _hill_log_ratio(samples, beta, upper, [tangent])
    except SymmetryKernelError as exc:
        stable = len(history) >= 2 and _dropped_stable(history[-2], history[-1])
        sets = [np.array2string(row["dropped"], precision=3) for row in history]
        degrees = [row["degree"] for row in history]
        state = "stable under refinement" if stable else "refinement stopped before the dropped set stabilized"
        raise SymmetryKernelError(
            f"{exc} ({state}; degrees {degrees}; dropped {sets})",
            exc.dropped, exc.next, exc.floor) from None
    n_remove = len(hill["dropped"])
    raw = -0.5 * hill["log_ratio"] - (d - n_remove) * math.log(beta)
    phase = 0.5 * math.log(2.0 * math.pi * b_int) if b_int > 0.0 else -math.inf
    log_sinh = 0.0
    if h_ts is not None:
        inv = 1.0 / np.sqrt(np.asarray(masses, dtype=np.float64))
        hw = inv[:, None] * np.asarray(h_ts, dtype=np.float64) * inv[None, :]
        ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
        order = np.argsort(np.abs(ev))
        vib = np.delete(ev, order[: int(n_external)])
        vib = np.sort(vib)
        for lam_v in vib[1:]:
            if lam_v > 0.0:
                log_sinh += math.log(2.0 * math.sinh(0.5 * beta * math.sqrt(lam_v)))
    logk = raw + phase + log_sinh - action
    return {
        "log_kappa": float(logk),
        "action": float(action),
        "b_int": float(b_int),
        "phase": float(phase),
        "raw": float(raw),
        "log_2sinh": float(log_sinh),
        "modes": int(hill["modes"]),
        "n_remove": int(n_remove),
        "dropped": [float(v) for v in hill["dropped"]],
        "next": None if hill.get("next") is None else float(hill["next"]),
        "kernel_floor": None if hill.get("kernel_floor") is None else float(hill["kernel_floor"]),
    }


def bead_log_kappa(coeff, beta, masses, pes, e_ts, beads):
    """One-dimensional ring-polymer log κ. The phase mode is the eigenvalue nearest zero."""
    if coeff.shape[1] != 1:
        raise ValueError("the bead window is the one-dimensional check")
    beads = int(beads)
    theta = 2.0 * math.pi * np.arange(beads) / beads
    x = (np.cos(theta[:, None] * np.arange(coeff.shape[0])[None, :]) @ coeff[:, 0]).copy()
    bn = beta / beads
    mass = float(masses[0])
    best, best_norm = None, None
    index = np.arange(beads)
    for _ in range(12):
        energy, grad, _ = pes(x[:, None], 1)
        lap = 2.0 * x - np.roll(x, 1) - np.roll(x, -1)
        residual = mass / bn ** 2 * lap + grad[:, 0]
        norm = float(np.max(np.abs(residual)))
        if best_norm is not None and norm >= best_norm:
            break
        best, best_norm = x.copy(), norm
        _, _, hessian = pes(x[:, None], 2)
        curv = hessian[:, 0, 0]
        matrix = np.diag(2.0 * mass / bn ** 2 + curv)
        matrix[index, (index + 1) % beads] -= mass / bn ** 2
        matrix[index, (index - 1) % beads] -= mass / bn ** 2
        x = x - np.linalg.lstsq(matrix, residual, rcond=None)[0]
    x = best
    _, _, hessian = pes(x[:, None], 2)
    matrix = np.diag(2.0 / bn ** 2 + hessian[:, 0, 0] / mass)
    matrix[index, (index + 1) % beads] -= 1.0 / bn ** 2
    matrix[index, (index - 1) % beads] -= 1.0 / bn ** 2
    eigenvalues = np.linalg.eigvalsh(matrix)
    zero = int(np.argmin(np.abs(eigenvalues)))
    kept = np.delete(eigenvalues, zero)
    energy, _, _ = pes(x[:, None], 0)
    b_n = mass * float(np.sum((np.roll(x, -1) - x) ** 2))
    action = bn * float(np.sum(energy - e_ts)) + b_n / (2.0 * bn)
    logk = (
        math.log(beads)
        - (beads - 1) * math.log(bn)
        - 0.5 * float(np.sum(np.log(np.abs(kept))))
        + 0.5 * math.log(2.0 * math.pi * beads * b_n / beta)
        - action
    )
    return float(logk)


def ratio4_extrapolation(counts, values, tolerance=0.2):
    """Richardson value from doublings whose successive drops stand in the ratio 4.

    log κ(N) = log κ(∞) + c / N² + higher even powers. Doubling multiplies the
    leading drop by 1/4, so a pair of drops is kept only when their ratio lies
    near 4. Finer pairs in that regime replace coarser ones. The extrapolation
    from a kept pair (N, 2N) is (4 f(2N) - f(N)) / 3.
    """
    counts = [int(n) for n in counts]
    values = [float(v) for v in values]
    by_count = dict(zip(counts, values))
    chosen = None
    for n in counts:
        if 2 * n not in by_count or 4 * n not in by_count:
            continue
        drop = by_count[n] - by_count[2 * n]
        drop_next = by_count[2 * n] - by_count[4 * n]
        if drop_next == 0.0 or drop * drop_next <= 0.0:
            continue
        ratio = drop / drop_next
        if abs(ratio - 4.0) > tolerance * 4.0:
            continue
        estimate = (4.0 * by_count[4 * n] - by_count[2 * n]) / 3.0
        chosen = {
            "log_kappa": float(estimate),
            "counts": [n, 2 * n, 4 * n],
            "drop_ratio": float(ratio),
            "drop": float(drop),
            "next_drop": float(drop_next),
        }
    if chosen is None:
        raise RuntimeError("no doubling window has successive drops in the ratio 4")
    return chosen
