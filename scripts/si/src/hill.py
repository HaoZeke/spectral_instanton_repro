"""Hill determinant of the instanton fluctuation operator.

The mass-weighted Jacobi operator L = -d^2/dtau^2 + W(tau) is represented in the
Fourier basis truncated at |j| <= M. Its primed log-determinant, divided by the
free-particle Matsubara product and completed by the closed sinh tail of the
mean curvature, is the N -> infinity limit of the ring-polymer raw term.
"""
import math
import time

import numpy as np

try:
    from numba import njit
except ImportError:  # the tail bound is the only compiled loop; the determinant runs without it
    def njit(fn=None, **_kwargs):
        if callable(fn):
            return fn

        def wrap(func):
            return func

        return wrap

EPS = float(np.finfo(np.float64).eps)


class SamplesTooCoarse(ValueError):
    """The samples of W cannot hold a window that meets the tolerance.

    A window M needs Fourier components up to 2M, so the caller doubles the
    sample count and scores again.
    """

# A truncation is allowed to move ln kappa by at most this amount. It is the
# same bar the head-to-head uses: a factor is counted as reaching the reference
# only when its relative error is below 1e-7, and a relative error in kappa is
# an absolute error in ln kappa.
LN_KAPPA_TARGET = 1e-7


def logdet_tolerance():
    """Absolute tolerance on a truncated piece of log(det'/det'_free).

    ln kappa moves by half of that log-det error. The comparison bar is split
    equally between the orbit and the fluctuation determinant, so each may
    move ln kappa by at most LN_KAPPA_TARGET/2. The log-det tests therefore
    use LN_KAPPA_TARGET itself: eta/2 equals half the bar.
    """
    return LN_KAPPA_TARGET


def action_tolerance():
    """Allowed absolute error in the instanton action.

    The rate multiplies by exp(-S), so an action error is an error in ln kappa.
    This is the orbit's half of LN_KAPPA_TARGET.
    """
    return 0.5 * LN_KAPPA_TARGET


def matsubara_j_cut(beta, power_sum, eta):
    """Smallest Matsubara index whose omitted 1/j^4 integral is at most eta.

    ∫_J^∞ (β / 2πj)^4 dj = (β/2π)^4 / (3 J^3). Multiplied by the omitted
    Fourier power this bounds the second-order tail left out of a finite sum.
    """
    pref = (beta / (2.0 * math.pi)) ** 4 * float(power_sum) / 3.0
    if pref <= eta:
        return 2
    return max(2, int(math.ceil((pref / eta) ** (1.0 / 3.0))))


def _resolved_j_cut(beta, modes, j_cut):
    if j_cut is not None:
        return int(j_cut)
    # No Fourier power was supplied. The exterior sum then keeps one further
    # octave, and the caller certifies that tail with the 1/j^4 remainder.
    return 2 * int(modes)


def fourier_vertex_nmax(w_hat, beta, eta):
    """Smallest Fourier index whose discarded power cannot move the log-det by eta.

    The omitted-power bound at cutoff 1 is P (beta/2π)^4 / 3. Applied to the
    power sitting past nmax, it is an upper bound on the second-order log-det
    change from dropping those vertices. The same nmax is used for every system.
    """
    nq = w_hat.shape[0]
    n_avail = nq // 2 - 1
    if n_avail < 1:
        raise SamplesTooCoarse("quadrature grid is too coarse for a Fourier tail")
    coeff = (beta / (2.0 * math.pi)) ** 4 / 3.0
    power = np.empty(n_avail)
    for n in range(1, n_avail + 1):
        power[n - 1] = float(np.sum(np.abs(w_hat[n % nq]) ** 2))
    tail = float(power.sum())
    nmax = 0
    for n in range(1, n_avail + 1):
        tail -= float(power[n - 1])
        nmax = n
        if tail * coeff <= eta:
            break
    return max(1, nmax)


def _sinh_tail(omega2, beta, modes):
    """sum_{j=M+1}^{inf} 2 log |(nu_j^2 + omega2) / nu_j^2|."""
    m = int(modes)
    if m < 1:
        raise ValueError("modes")
    nu = 2.0 * math.pi * np.arange(1, m + 1) / beta
    partial = float(np.sum(np.log(np.abs(nu**2 + omega2)) - np.log(nu**2)))
    if omega2 > 0.0:
        arg = 0.5 * beta * math.sqrt(omega2)
        # sinh(arg)/arg = prod_{j=1}^inf (nu_j^2+omega2)/nu_j^2
        full = math.log(math.sinh(arg) / arg)
    elif omega2 < 0.0:
        arg = 0.5 * beta * math.sqrt(-omega2)
        full = math.log(abs(math.sin(arg) / arg))
    else:
        full = 0.0
    return 2.0 * (full - partial)


def coupling_logdet_tail(w_hat, omega, rotations, beta, modes, nmax=None, j_cut=None):
    """Second-order correction to log det from the Fourier modes of W.

    log det(I + G δW) = -1/2 Tr (G δW)² + ..., and Tr GδW = 0 because δW has
    zero mean. Pairs of Matsubara indices that are not both inside the retained
    Hill block are absent from that block and from the sinh tail.
    """
    if nmax is None:
        nmax = fourier_vertex_nmax(w_hat, beta, logdet_tolerance())
    acc = 0.0
    for n in range(1, nmax + 1):
        for sign in (1, -1):
            nn = sign * n
            un = rotations.T @ w_hat[nn % w_hat.shape[0]] @ rotations
            mag2 = np.abs(un) ** 2
            if not mag2.any():
                continue
            ext = _exterior_matrix(nn, omega, beta, modes, j_cut)
            acc += float(np.sum(mag2 * ext))
    return -0.5 * acc


def _green(js, omega, nu):
    """1 / (nu j^2 + omega), zero where the denominator is below its own rounding.

    A cancelled denominator smaller than a rounding of nu j^2 + |omega| is not
    a curvature.
    """
    den = nu * js[:, None] ** 2 + omega[None, :]
    out = np.zeros_like(den)
    ok = np.abs(den) > EPS * (nu * js[:, None] ** 2 + np.abs(omega)[None, :])
    out[ok] = 1.0 / den[ok]
    return out


def _curvature_weight(u):
    """π coth(π √u)/√u, continued to -π cot(π √(-u))/√(-u) for u < 0."""
    if not math.isfinite(u) or u == 0.0:
        return None
    if u > 0.0:
        s = math.sqrt(u)
        y = math.pi * s
        if y < 1.0e-6:
            return 1.0 / u + math.pi ** 2 / 3.0
        if y > 40.0:
            e = math.exp(-2.0 * y)
            coth = 1.0 + 2.0 * e / (1.0 - e)
        else:
            coth = math.cosh(y) / math.sinh(y)
        weight = math.pi * coth / s
    else:
        s = math.sqrt(-u)
        y = math.pi * s
        sine = math.sin(y)
        if abs(sine) <= 1.0e-10:
            return None
        weight = -math.pi * math.cos(y) / sine / s
    if not math.isfinite(weight):
        return None
    return weight


def _weighted_piece(u, v, n2):
    weight = _curvature_weight(u)
    if weight is None:
        return None
    re = n2 + v - u
    mod2 = re * re + 4.0 * n2 * u
    if not math.isfinite(mod2) or mod2 == 0.0:
        return None
    term = weight * re / mod2
    if not math.isfinite(term):
        return None
    return term


def _pair_omitting_zero(n2, other):
    """Sum over j ≠ 0 of 1/(j² ((j-n)² + other))."""
    weight = _curvature_weight(other)
    if weight is None:
        return None
    nn = n2 + other
    if not math.isfinite(nn) or nn == 0.0:
        return None
    first = math.pi ** 2 / (3.0 * nn) - 1.0 / (nn * nn) - (2.0 * n2 - 2.0 * other) / (nn ** 3)
    second = weight * (n2 - other) / (nn * nn)
    total = first + second
    if not math.isfinite(total):
        return None
    return total


def _equal_square(u):
    """Sum over every integer of 1/(j² + u)². None at a real pole."""
    if not math.isfinite(u) or u == 0.0:
        return None
    if u > 0.0:
        s = math.sqrt(u)
        y = math.pi * s
        if y < 1.0e-4:
            total = 1.0 / (u * u) + math.pi ** 4 / 45.0
        elif y > 40.0:
            e = math.exp(-y)
            e2 = e * e
            coth = 1.0 + 2.0 * e2 / (1.0 - e2)
            csch = 2.0 * e / (1.0 - e2)
            total = math.pi * coth / (2.0 * s ** 3) + math.pi ** 2 * csch * csch / (2.0 * s * s)
        else:
            sinh = math.sinh(y)
            coth = math.cosh(y) / sinh
            total = math.pi * coth / (2.0 * s ** 3) + math.pi ** 2 / (sinh * sinh * 2.0 * s * s)
    else:
        t = math.sqrt(-u)
        y = math.pi * t
        sine = math.sin(y)
        if abs(sine) <= 1.0e-10:
            return None
        cot = math.cos(y) / sine
        total = math.pi * cot / (2.0 * t ** 3) + math.pi ** 2 / (sine * sine * 2.0 * t * t)
    if not math.isfinite(total):
        return None
    return total


def _pair_both_zero(n):
    """Sum over j not in {0, n} of 1/(j² (j-n)²)."""
    if n == 0:
        return math.pi ** 4 / 45.0
    n2 = float(n * n)
    return 2.0 * math.pi ** 2 / (3.0 * n2) - 6.0 / (n2 * n2)


def _dimensionless_pair(n, u, v):
    n2 = float(n * n)
    if u == 0.0 and v == 0.0:
        return _pair_both_zero(n)
    if n == 0 and u == v:
        return _equal_square(u)
    if u == 0.0:
        return _pair_omitting_zero(n2, v)
    if v == 0.0:
        return _pair_omitting_zero(n2, u)
    left = _weighted_piece(u, v, n2)
    right = _weighted_piece(v, u, n2)
    if left is None or right is None:
        return None
    total = left + right
    if not math.isfinite(total):
        return None
    return total


def _matsubara_pair_sum(n, omega_a, omega_b, nu):
    """Sum of g(j) g(j-n) over every integer j, g = 1/(ν j² + ω)."""
    if not (math.isfinite(nu) and nu > 0.0 and math.isfinite(omega_a) and math.isfinite(omega_b)):
        return None
    dimless = _dimensionless_pair(n, omega_a / nu, omega_b / nu)
    if dimless is None:
        return None
    total = dimless / (nu * nu)
    if not math.isfinite(total):
        return None
    return total


def _green_is_dropped(j, omega, nu):
    den = nu * float(j * j) + omega
    return not (abs(den) > EPS * (nu * float(j * j) + abs(omega)))


def _exterior_matrix_closed(n, omega, beta, modes):
    """Closed exterior sum, or None when a pole forces the integral tail."""
    nu = (2.0 * math.pi / beta) ** 2
    lo = max(-modes, -modes + n)
    hi = min(modes, modes + n)
    omega = np.asarray(omega, dtype=float)
    if lo <= hi:
        for j in range(lo, hi + 1):
            for curvature in omega:
                if _green_is_dropped(j, curvature, nu) and not (curvature == 0.0 and j == 0):
                    return None
                if _green_is_dropped(j - n, curvature, nu) and not (
                    curvature == 0.0 and j == n
                ):
                    return None
    d = omega.shape[0]
    ext = np.zeros((d, d))
    for a in range(d):
        for b in range(d):
            full = _matsubara_pair_sum(n, omega[a], omega[b], nu)
            if full is None:
                return None
            interior = 0.0
            if lo <= hi:
                js = np.arange(lo, hi + 1)
                left = _green(js, omega, nu)[:, a]
                right = _green(js - n, omega, nu)[:, b]
                interior = float(np.dot(left, right))
            value = full - interior
            if not math.isfinite(value):
                return None
            ext[a, b] = value
    return ext


def _exterior_matrix_integral(n, omega, beta, modes, j_cut):
    """Discrete window plus the two-sided integral through J^{-7}.

    The integral from J of the Laurent series is not the discrete tail. The
    first omitted Euler-Maclaurin endpoint is O(J^{-4}), larger than the
    J^{-5} and J^{-7} terms kept here. This path is the fallback at a real
    Matsubara pole.
    """
    j_cut = _resolved_j_cut(beta, modes, j_cut)
    lo = max(-modes, -modes + n)
    hi = min(modes, modes + n)
    js = np.concatenate((np.arange(-j_cut, lo), np.arange(hi + 1, j_cut + 1)))
    nu = (2.0 * math.pi / beta) ** 2
    ext = _green(js, omega, nu).T @ _green(js - n, omega, nu)
    fac = (beta / (2.0 * math.pi)) ** 2
    a2 = fac * np.asarray(omega, dtype=float)
    n2 = float(n * n)
    J = float(j_cut)
    scale = fac ** 2
    m7 = (
        2.0 * a2[:, None] ** 2 + 2.0 * a2[None, :] ** 2 + 2.0 * a2[:, None] * a2[None, :]
        - 6.0 * a2[:, None] * n2 - 20.0 * a2[None, :] * n2 + 10.0 * n2 * n2
    ) / 7.0
    ext = ext + scale * (
        2.0 / (3.0 * J ** 3)
        + (6.0 * n2 - 2.0 * a2[:, None] - 2.0 * a2[None, :]) / (5.0 * J ** 5)
        + m7 / J ** 7
    )
    return ext


def _exterior_matrix(n, omega, beta, modes, j_cut):
    """Exterior pair sums for every curvature pair, shape (d, d)."""
    closed = _exterior_matrix_closed(n, omega, beta, modes)
    if closed is not None:
        return closed
    return _exterior_matrix_integral(n, omega, beta, modes, j_cut)


def _mode_slices(d, k):
    """Column slice of cosine (and sine, if k>0) blocks in the real basis."""
    if k == 0:
        return slice(0, d), None
    base = d + (k - 1) * 2 * d
    return slice(base, base + d), slice(base + d, base + 2 * d)


def _real_hill_matrix(w_hat, beta, modes, band):
    """Real symmetric Hill matrix in the cosine/sine basis, Fourier band `band`.

    Ordering is c_0, then (c_k, s_k) for k = 1..M. The kinetic term is diagonal.
    Couplings are the real and imaginary parts of Ŵ_n for |n|≤band:
    <c_j|W|c_k> = Re Ŵ_{j-k} + Re Ŵ_{j+k},
    <s_j|W|s_k> = Re Ŵ_{j-k} − Re Ŵ_{j+k},
    <c_j|W|s_k> = Im Ŵ_{j-k} − Im Ŵ_{j+k},
    with the k = 0 row carrying an extra √2.
    The pair loop runs over the lag, and the blocks at that lag are stacked
    into one gemm-sized add.
    """
    nq, d, _ = w_hat.shape
    modes = int(modes)
    band = int(band)
    n = d * (2 * modes + 1)
    A = np.zeros((n, n))
    re = np.real(w_hat)
    im = np.imag(w_hat)
    eye = np.eye(d)
    zero = np.zeros((d, d))

    def coeff(n_mode, part):
        if abs(n_mode) > band:
            return zero
        return re[n_mode % nq] if part == "re" else im[n_mode % nq]

    r0 = re[0]
    for k in range(modes + 1):
        nu2 = (2.0 * math.pi * k / beta) ** 2
        sc, ss = _mode_slices(d, k)
        A[sc, sc] += nu2 * eye + r0
        if k == 0:
            continue
        A[ss, ss] += nu2 * eye + r0
        r2 = coeff(2 * k, "re")
        i2 = coeff(2 * k, "im")
        A[sc, sc] += r2
        A[ss, ss] -= r2
        A[sc, ss] -= i2
        A[ss, sc] -= i2
        if k <= band:
            rc, ic = re[k % nq], im[k % nq]
            A[slice(0, d), sc] += math.sqrt(2.0) * rc
            A[sc, slice(0, d)] += math.sqrt(2.0) * rc
            A[slice(0, d), ss] -= math.sqrt(2.0) * ic
            A[ss, slice(0, d)] -= math.sqrt(2.0) * ic
    lag_max = min(band, modes - 1)
    for lag in range(1, lag_max + 1):
        r_neg = re[(-lag) % nq]
        i_neg = im[(-lag) % nq]
        i_pos = im[lag % nq]
        js = np.arange(1, modes - lag + 1)
        ks = js + lag
        sum_idx = js + ks
        use = np.abs(sum_idx) <= band
        r_sum = np.zeros((js.size, d, d))
        i_sum = np.zeros((js.size, d, d))
        if np.any(use):
            r_sum[use] = re[sum_idx[use] % nq]
            i_sum[use] = im[sum_idx[use] % nq]
        C = r_neg + r_sum
        S = r_neg - r_sum
        Mjs = i_neg - i_sum
        # Mkj = coeff(k-j) - coeff(k+j) = I(lag) - I(j+k)
        Mkj = i_pos - i_sum
        for p, (j, k) in enumerate(zip(js, ks)):
            jc, jsli = _mode_slices(d, int(j))
            kc, ksli = _mode_slices(d, int(k))
            A[jc, kc] += C[p]
            A[kc, jc] += C[p].T
            A[jsli, ksli] += S[p]
            A[ksli, jsli] += S[p].T
            A[jc, ksli] += Mjs[p]
            A[ksli, jc] += Mjs[p].T
            A[kc, jsli] += Mkj[p]
            A[jsli, kc] += Mkj[p].T
    return 0.5 * (A + A.T)


def matsubara_tail_remainder(delta):
    """Bound the 1/j^4 tail past 2J from the difference of the sums to J and to 2J.

    A tail ∫_J^∞ j^{-4} dj leaves a fraction 1/8 beyond 2J, and the piece
    between J and 2J is 7/8 of the tail past J. The unseen remainder is
    therefore |Δ|/7. The third-order diagram decays at least this fast.
    """
    return abs(float(delta)) / 7.0


def third_order_logdet_tail(w_hat, omega, rotations, beta, modes, nmax=None, j_margin=None, j_cut=None):
    """(1/3) Tr_ext (G δW)^3, the exterior third-order piece of log det(I+G δW).

    Diagrams with every Matsubara index inside |j|≤M are already in the
    numerical Hill determinant. This adds the diagrams with at least one
    index outside that block. A denominator smaller than machine epsilon
    times the Matsubara scale is not a representable curvature and is omitted.
    nmax defaults to the Fourier index from fourier_vertex_nmax.
    """
    nq, d, _ = w_hat.shape
    modes = int(modes)
    if nmax is None:
        nmax = fourier_vertex_nmax(w_hat, beta, logdet_tolerance())
    nmax = int(nmax)
    if j_cut is not None:
        jmax = int(j_cut)
    else:
        margin = modes if j_margin is None else int(j_margin)
        jmax = max(modes + margin, 2 * nmax + 2)
    ut = {}
    for n in range(-2 * nmax, 2 * nmax + 1):
        if n == 0:
            continue
        ut[n] = rotations.T @ w_hat[n % nq] @ rotations
    ns = [n for n in range(-nmax, nmax + 1) if n != 0]
    js = np.arange(-jmax, jmax + 1)
    nu = (2.0 * math.pi / beta) ** 2
    green = _green(js, omega, nu)

    def shifted(s):
        out = np.zeros_like(green)
        if s == 0:
            return green
        if abs(s) >= green.shape[0]:
            return out
        if s > 0:
            out[s:] = green[:-s]
        else:
            out[:s] = green[-s:]
        return out

    acc = 0.0
    ms = [m for m in ns]
    um = np.stack([ut[m] for m in ms], axis=0)
    for n in ns:
        gn = shifted(n)
        left = green[:, :, None] * ut[n][None, :, :] * gn[:, None, :]
        gps = []
        ups = []
        keep = []
        for im, m in enumerate(ms):
            p = -(n + m)
            if p == 0 or p not in ut:
                continue
            keep.append(im)
            gps.append(shifted(n + m))
            ups.append(ut[p])
        if not keep:
            continue
        gp = np.stack(gps, axis=0)
        up = np.stack(ups, axis=0)
        um_k = um[keep]
        jn = js - n
        # one exterior mask per retained m
        masks = []
        for m in (ms[i] for i in keep):
            jp = jn - m
            masks.append(np.maximum(np.maximum(np.abs(js), np.abs(jn)), np.abs(jp)) > modes)
        mask = np.stack(masks, axis=0)
        # left[j,a,b], um[m,b,c], gp[m,j,c], up[m,a,c], exterior mask[m,j]
        mid = um_k[:, None, :, :] * gp[:, :, None, :]
        prod = np.matmul(left[None, :, :, :], mid)
        term = np.real(np.sum(prod * np.swapaxes(up, -1, -2)[:, None, :, :], axis=(2, 3)))
        acc += float(np.sum(term * mask))
    return acc / 3.0


def _block_logabs_and_inertia(a, zero=None):
    """Signed-log absolute determinant and the count of eigenvalues below -zero.

    Bunch-Kaufman D is block diagonal. det(A) = det(D) because the unit
    triangular factor and the symmetric permutation contribute only a sign.
    By Sylvester's law of inertia D has the signs of the eigenvalues of A.
    zero defaults to the kernel shift of A.
    """
    from scipy.linalg import ldl

    a = np.ascontiguousarray(a, dtype=np.float64)
    if zero is None:
        zero = _kernel_shift(a)
    _lu, d, _perm = ldl(a, lower=True)
    n = d.shape[0]
    acc = 0.0
    n_neg = 0
    i = 0
    while i < n:
        if i + 1 < n and d[i + 1, i] != 0.0:
            block = d[i:i + 2, i:i + 2]
            acc += float(np.linalg.slogdet(block)[1])
            ev = np.linalg.eigvalsh(block)
            n_neg += int(np.sum(ev < -zero))
            i += 2
        else:
            val = float(d[i, i])
            acc += math.log(abs(val))
            n_neg += int(val < -zero)
            i += 1
    return acc, n_neg


def _kernel_shift(a):
    """Shift that sits above roundoff in the kernel and below chemical curvature.

    Square root of machine precision, times the mean absolute diagonal.
    """
    return math.sqrt(EPS) * float(np.mean(np.abs(np.diag(a))))


def _primed_ldl(a, n_remove, shift=None):
    """log|det'| by a bordered Bunch-Kaufman factorization.

    Shift-invert subspace iteration isolates the n_remove eigenvalues nearest
    zero. The trial space is twice that dimension, one guard direction for
    each targeted mode. Iteration stops when the largest Ritz residual falls
    to the kernel shift, which is the roundoff floor of those eigenvalues.
    Bordering with the resulting basis removes those modes, and the absolute
    determinant of the border equals the product of the remaining eigenvalues.
    """
    from scipy.linalg import lu_factor, lu_solve

    a = np.asarray(a, dtype=np.float64)
    n = a.shape[0]
    k = int(n_remove)
    if k <= 0:
        logabs, n_neg = _block_logabs_and_inertia(a)
        return logabs, n_neg, []
    if shift is None:
        shift = _kernel_shift(a)
    trial = min(n - 1, 2 * k)
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(n, trial)))
    factor = lu_factor(a + shift * np.eye(n))
    prev_resid = math.inf
    while True:
        q, _ = np.linalg.qr(lu_solve(factor, q))
        aq = a @ q
        ev, vec = np.linalg.eigh(q.T @ aq)
        ritz = q @ vec
        resid = np.linalg.norm(aq @ vec - ritz * ev[None, :], axis=0)
        worst = float(np.max(resid))
        # Stop at the roundoff floor, or when a further pass no longer reduces it.
        if worst <= shift or worst >= prev_resid:
            break
        prev_resid = worst
    order = np.argsort(np.abs(ev))[:k]
    q = ritz[:, order]
    q, _ = np.linalg.qr(q)
    ray = np.linalg.eigvalsh(q.T @ (a @ q))
    bordered = np.zeros((n + k, n + k))
    bordered[:n, :n] = a
    bordered[:n, n:] = q
    bordered[n:, :n] = q.T
    logabs, n_border = _block_logabs_and_inertia(bordered, zero=shift)
    # Each border constraint removes one kernel direction from the inertia.
    # What remains below -shift is a physical negative curvature.
    n_neg = max(int(n_border) - k, 0)
    return logabs, n_neg, [float(v) for v in ray]


def vertex_shell(w_hat):
    """Fourier l1 weights of W and the smallest shell whose trilinear tail is ≤ 1.

    A diagram trilinear in the vertices changes by at most three times the
    omitted l1 weight when one vertex is taken from the tail. The returned
    nmax is the smallest power of two for which that relative factor is at
    most one, so the tail is not the dominant vertex.
    """
    nq = w_hat.shape[0]
    n_avail = nq // 2 - 1
    norms = np.empty(n_avail)
    for n in range(1, n_avail + 1):
        norms[n - 1] = float(np.linalg.norm(w_hat[n % nq]))
    total = float(norms.sum())
    nmax = 2
    relative = 1.0
    if total > 0.0:
        while True:
            tail = float(norms[nmax:].sum()) if nmax < norms.size else 0.0
            relative = 3.0 * tail / total
            if relative <= 1.0 or nmax * 2 >= n_avail:
                break
            nmax *= 2
    return norms, int(nmax), float(relative)


@njit(cache=True)
def _tail_bound_numba(U, omega, nu, ns, nmax, modes, d):
    """Sum of ||A||_F ||Um||_F ||C||_F over the Matsubara tail |j| in (2M, 4M]."""
    off = 2 * nmax
    acc = 0.0
    for jabs in range(2 * modes + 1, 4 * modes + 1):
        for sign in (1, -1):
            j = sign * jabs
            j2 = j * j
            for ia in range(ns.size):
                n = ns[ia]
                jn = j - n
                jn2 = jn * jn
                for ib in range(ns.size):
                    m = ns[ib]
                    p = -(n + m)
                    if p == 0 or p > 2 * nmax or p < -2 * nmax:
                        continue
                    jp = jn - m
                    jp2 = jp * jp
                    sA = 0.0
                    sB = 0.0
                    sC = 0.0
                    for b in range(d):
                        denb = nu * jn2 + omega[b]
                        gb = 0.0 if abs(denb) <= EPS * (nu * jn2 + abs(omega[b])) else 1.0 / denb
                        gb2 = gb * gb
                        for a in range(d):
                            den0 = nu * j2 + omega[a]
                            g0 = 0.0 if abs(den0) <= EPS * (nu * j2 + abs(omega[a])) else 1.0 / den0
                            ur = U[off + n, a, b].real
                            ui = U[off + n, a, b].imag
                            sA += (g0 * g0) * (ur * ur + ui * ui) * gb2
                            br = U[off + m, b, a].real
                            bi = U[off + m, b, a].imag
                            sB += br * br + bi * bi
                    for c in range(d):
                        denc = nu * jp2 + omega[c]
                        gc = 0.0 if abs(denc) <= EPS * (nu * jp2 + abs(omega[c])) else 1.0 / denc
                        gc2 = gc * gc
                        for a in range(d):
                            pr = U[off + p, a, c].real
                            pi = U[off + p, a, c].imag
                            sC += gc2 * (pr * pr + pi * pi)
                    acc += (sA ** 0.5) * (sB ** 0.5) * (sC ** 0.5)
    return acc


def diagram_matsubara_bound(w_hat, omega, rotations, beta, modes, nmax):
    """Frobenius bound on the diagram's Matsubara tail between 2M and 4M.

    |sum_abc g0_a Un_ab gn_b Um_bc gp_c Up_ac| ≤ ||A||_F ||Um||_F ||C||_F
    with A_ab = g0_a Un_ab gn_b and C_ac = gp_c Up_ac. On a random contraction
    this factor is about one, so the triangle inequality is the tail bound.
    """
    nq, d, _ = w_hat.shape
    modes = int(modes)
    nmax = int(nmax)
    off = 2 * nmax
    U = np.zeros((4 * nmax + 1, d, d), dtype=np.complex128)
    for n in range(1, 2 * nmax + 1):
        block = rotations.T @ w_hat[n % nq] @ rotations
        U[off + n] = block
        U[off - n] = np.conjugate(block)
    ns = np.array([n for n in range(-nmax, nmax + 1) if n != 0], dtype=np.int64)
    nu = (2.0 * math.pi / beta) ** 2
    return float(_tail_bound_numba(U, np.ascontiguousarray(omega), nu, ns, nmax, modes, d))


def _evaluate_cutoff(power, scale, w_hat, omega, rotations, beta, m, tol, norms, nmax, relative):
    omitted = float(power[m:].sum()) if m < power.size else 0.0
    bound = 0.5 * omitted * scale * (2.0 / (3.0 * m ** 3))
    third = float(third_order_logdet_tail(
        w_hat, omega, rotations, beta, m, nmax=nmax
    ))
    # The computed diagram omits vertices past nmax. The trilinear factor
    # bounds that omission relative to the diagram itself.
    third_band = abs(third) * (1.0 + relative)
    return {
        "modes": int(m),
        "omitted_power": omitted,
        "bound": float(bound),
        "third_order": third,
        "third_band": float(third_band),
        "vertex_nmax": int(nmax),
        "vertex_relative": float(relative),
        "test_met": bool(bound < tol and third_band < tol),
    }


def _geometric_mode(m0, third0, m1, third1, tol, nmax):
    """Cutoff implied by a geometric diagram tail, or None when it does not advance.

    An analytic periodic orbit has Fourier coefficients that decay
    geometrically, and the exterior diagram tracks that decay. Two measured
    values fix |third(M)| = A r^M. The returned cutoff is the smallest integer
    at which that model meets tol. The caller evaluates it; nothing here is
    accepted unseen.
    """
    a0 = abs(float(third0))
    a1 = abs(float(third1))
    if m1 <= m0 or not (a0 > a1 > tol):
        return None
    ratio = a1 / a0
    if not (0.0 < ratio < 1.0):
        return None
    steps = math.log(tol / a1) / math.log(ratio)
    if steps <= 0.0:
        return None
    guess = int(math.ceil(m1 + (m1 - m0) * steps))
    if guess <= m1 or guess >= nmax:
        return None
    return guess


def select_modes(w_hat, omega, rotations, beta, tol=None):
    """Smallest Fourier cutoff whose omitted diagrams stay under the log-det bar.

    The omitted-power bound is eq. (the 1/M^3 integral). The third-order
    exterior diagram is evaluated on that cutoff. Both must lie strictly under
    tol, which defaults to logdet_tolerance(). The search starts at the
    smallest legal cutoff, M=2, and doubles. Two successive diagrams predict
    the geometric crossing; a miss is refit from the latest pair. Doubling
    resumes when the prediction does not advance. If no legal cutoff passes,
    the call fails.
    """
    if tol is None:
        tol = logdet_tolerance()
    nq = w_hat.shape[0]
    nmax = nq // 2 - 1
    # Mode k couples through the weight at 2k. That bin lies strictly below
    # Nyquist only when 4k < nq.
    mode_limit = nq // 4
    if nmax <= 2 or mode_limit <= 2:
        raise SamplesTooCoarse("quadrature grid is too coarse for a Hill cutoff")
    power = np.empty(nmax)
    for n in range(1, nmax + 1):
        power[n - 1] = float(np.sum(np.abs(w_hat[n % nq]) ** 2))
    scale = (beta / (2.0 * math.pi)) ** 4
    j_cut = matsubara_j_cut(beta, float(power.sum()), tol)
    norms, v_nmax, relative = vertex_shell(w_hat)
    tried = []
    seen = set()
    passed = None
    dyadic = 2

    def consider(m):
        nonlocal passed
        m = int(m)
        if m in seen or m < 2 or m >= mode_limit:
            return None
        row = _evaluate_cutoff(
            power, scale, w_hat, omega, rotations, beta, m, tol, norms, v_nmax, relative
        )
        seen.add(m)
        tried.append(row)
        if row["test_met"]:
            # One further vertex shell, then the Fourier decay of the shell
            # after that, then the Matsubara tail past two cutoffs.
            n_lo = int(row["vertex_nmax"])
            n_hi = min(nmax - 1, n_lo * 2)
            long = float(third_order_logdet_tail(
                w_hat, omega, rotations, beta, m, nmax=n_hi
            ))
            delta = abs(long - row["third_order"])
            nxt = n_hi * 2
            if delta == 0.0 or nxt > norms.size:
                # A vanishing diagram has no vertex tail. Past the grid there
                # is no further shell to sum.
                shell_rem = 0.0
            elif norms[n_hi - 1] > 0.0 and norms[nxt - 1] < norms[n_hi - 1]:
                r = float(norms[nxt - 1] / norms[n_hi - 1])
                shell_rem = delta * r / (1.0 - r)
            else:
                # The spectrum is not yet geometric. The measured increment
                # is the bound in hand.
                shell_rem = delta
            # The diagram stored above stops at two Matsubara cutoffs.
            # The Frobenius bound covers the shell out to four cutoffs.
            tail_rem = diagram_matsubara_bound(w_hat, omega, rotations, beta, m, n_hi)
            row["third_short"] = row["third_order"]
            row["third_order"] = long
            row["vertex_remainder"] = float(shell_rem)
            row["matsubara_remainder"] = float(tail_rem)
            row["test_met"] = bool(
                row["bound"] < tol and abs(long) + shell_rem + tail_rem < tol
            )
            if row["test_met"]:
                passed = row
        return row

    consider(dyadic)
    while passed is None:
        pred = None
        if len(tried) >= 2:
            # The acceptance test inflates |third| by the vertex-tail factor,
            # so the geometric model aims at that tighter level.
            aim = tol / (1.0 + relative) if relative > -1.0 else tol
            pred = _geometric_mode(
                tried[-2]["modes"], tried[-2]["third_order"],
                tried[-1]["modes"], tried[-1]["third_order"],
                aim, mode_limit,
            )
        if pred is not None and pred not in seen:
            consider(pred)
            continue
        last_m = tried[-1]["modes"]
        step = 2
        while step * 2 <= last_m:
            step *= 2
        nxt = step * 2
        while nxt in seen and nxt < mode_limit:
            nxt *= 2
        if nxt >= mode_limit:
            break
        dyadic = nxt
        if consider(dyadic) is None:
            break
    if passed is None:
        last = tried[-1]
        raise SamplesTooCoarse(
            "no Hill cutoff below the sample Nyquist index meets the tolerance "
            f"{tol}: last M={last['modes']} bound={last['bound']} "
            f"third_order={last['third_order']}"
        )
    chosen = passed
    return {
        "modes": int(chosen["modes"]),
        "bound": chosen["bound"],
        "third_order": chosen["third_order"],
        "vertex_nmax": chosen.get("vertex_nmax"),
        "vertex_remainder": chosen.get("vertex_remainder"),
        "matsubara_remainder": chosen.get("matsubara_remainder"),
        "omitted_power": chosen["omitted_power"],
        "tolerance": float(tol),
        "ln_kappa_target": float(LN_KAPPA_TARGET),
        "matsubara_j_cut": int(j_cut),
        "test_met": True,
        "tried": tried,
    }


def hill_log_ratio(w_samples, beta, n_remove, modes=None, coupling_tail=True):
    """log(det' L / det' L_free) including the mean-curvature tail.

    w_samples: (nq, d, d) samples of the mass-weighted Hessian on a uniform
    periodic grid. The n_remove zero modes are the eigenvalues nearest zero,
    removed by a bordered factorization (_primed_ldl).
    """
    w = np.asarray(w_samples, dtype=np.float64)
    nq, d, _ = w.shape
    w_hat = np.fft.fft(w, axis=0) / nq
    selection = None
    if modes is None:
        mean0 = 0.5 * (w_hat[0].real + w_hat[0].real.T)
        omega0, rot0 = np.linalg.eigh(mean0)
        selection = select_modes(w_hat, omega0, rot0, beta)
        modes = selection["modes"]
    modes = int(modes)
    if modes < 2 or 4 * modes >= nq:
        raise SamplesTooCoarse("quadrature grid is too coarse for a Hill section")
    idx = np.arange(-modes, modes + 1)
    nu2 = (2.0 * math.pi * idx / beta) ** 2
    # Every Fourier component of W that couples two retained modes, |j - k| <= 2M.
    band = 2 * modes
    t0 = time.perf_counter()
    real = _real_hill_matrix(w_hat, beta, modes, band)
    logdet_inst, n_neg, drop_abs = _primed_ldl(real, n_remove)
    solver = "ldl"
    det_seconds = time.perf_counter() - t0
    # Free reference: drop the d constant modes (j = 0), keep every direction.
    free = d * float(np.sum(np.log(nu2[nu2 > 0.0])))
    mean = w_hat[0].real
    mean = 0.5 * (mean + mean.T)
    omega, rotations = np.linalg.eigh(mean)
    tail = 0.0
    for om in omega:
        tail += _sinh_tail(float(om), beta, modes)
    coupling = 0.0
    third = 0.0
    j_cut = None
    t1 = time.perf_counter()
    if coupling_tail:
        power_sum = 0.0
        nmax_pow = nq // 2 - 1
        for n in range(1, nmax_pow + 1):
            power_sum += float(np.sum(np.abs(w_hat[n % nq]) ** 2))
        j_cut = matsubara_j_cut(beta, power_sum, logdet_tolerance())
        coupling = coupling_logdet_tail(
            w_hat, omega, rotations, beta, modes, j_cut=j_cut
        )
        if selection is not None and selection.get("matsubara_remainder") is not None:
            third = float(selection["third_order"])
        else:
            _norms, v_nmax, _rel = vertex_shell(w_hat)
            third = float(third_order_logdet_tail(
                w_hat, omega, rotations, beta, modes, nmax=v_nmax
            ))
            # An explicit cutoff reproduces a chosen truncation. The adaptive
            # search is what refuses a cutoff whose tail bound exceeds the
            # tolerance. The diagram added here is the computed exterior sum.
        coupling = coupling + third
    tail_seconds = time.perf_counter() - t1
    logdet_inst = logdet_inst + coupling
    log_ratio = logdet_inst - free + tail
    # The free product omits the d constant modes. The instanton product omits
    # only n_remove zero modes, so d-n_remove finite constant-mode eigenvalues
    # remain. Their Matsubara normalisation against beta^2 per omitted free
    # zero supplies this term; it vanishes in one dimension, where d=n_remove.
    raw = -0.5 * log_ratio - (d - n_remove) * math.log(beta)
    return {
        "log_ratio": float(log_ratio),
        "raw": float(raw),
        "modes": int(modes),
        "n_negative_kept": n_neg,
        "dropped_abs": drop_abs,
        "mean_eigenvalues": [float(v) for v in omega],
        "logdet_inst": logdet_inst,
        "tail": float(tail),
        "coupling": float(coupling),
        "third_order": float(third),
        "det_seconds": float(det_seconds),
        "tail_seconds": float(tail_seconds),
        "solver": solver,
        "fourier_band": int(band),
        "matsubara_j_cut": int(j_cut) if coupling_tail else None,
        "cutoff": selection,
    }
