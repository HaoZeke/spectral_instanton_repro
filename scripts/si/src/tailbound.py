"""A posteriori cosine-tail bound for the blind stopping rule.

The strip half-width is the smallest algebraic-corrected ratio of the
resolved tail. The majorant covers those modes and is extended past the
last computed cosine. It does not call the potential and it does not
look at a second resolution. The action uses a curvature bound and the
log-determinant uses a spectral gap. With the blind stop on and a shape
set, the cosine count stops when that bound on ln kappa is inside the
tolerance. Otherwise the successive-action test stays in charge.
"""
import math

import numpy as np

P_MAX = 2.0
NOISE = 32.0
ETA_FLOOR = 1.0e-4

_BLIND = False
_SHAPE = None


def set_blind_cosine_stop(on):
    global _BLIND
    _BLIND = bool(on)


def blind_cosine_stop():
    return _BLIND


def set_orbit_shape(shape):
    """shape is (hess, hess_lip, gap), or None to clear it."""
    global _SHAPE
    _SHAPE = None if shape is None else tuple(float(v) for v in shape)


def orbit_shape():
    return _SHAPE


def eckart_shape(gap):
    """V = sech^2(x): |V''| <= 2 and |V'''| <= 16."""
    return (2.0, 16.0, float(gap))


def _sum_shift_squares(k_start, rho):
    if rho == 0.0:
        return float(k_start * k_start)
    k = float(k_start)
    one = 1.0 - rho
    return k * k / one + 2.0 * k * rho / (one * one) + rho * (1.0 + rho) / (one * one * one)


def _envelope(mag):
    peak = float(np.max(mag)) if len(mag) else 0.0
    if peak == 0.0 or len(mag) < 2:
        return {"empty": True, "stable": True, "amp": 0.0, "q": 0.0, "k0": 0, "eta": math.inf}
    floor = NOISE * np.finfo(np.float64).eps * peak
    idx = [k for k in range(4, len(mag)) if mag[k] > floor]
    if len(idx) < 5:
        return {"empty": False, "stable": False, "amp": 0.0, "q": 1.0, "k0": 0, "eta": 0.0}
    window = idx[-min(8, len(idx)):]
    etas = []
    for k0, k1 in zip(window, window[1:]):
        raw = math.log(mag[k0] / mag[k1]) / (k1 - k0)
        etas.append(raw - P_MAX / k0)
    eta_min = min(etas)
    spread = max(etas) - eta_min
    mean = sum(etas) / len(etas)
    stable = eta_min > ETA_FLOOR and spread <= 0.5 * abs(mean) + 0.08
    if eta_min <= 0.0:
        return {"empty": False, "stable": False, "amp": 0.0, "q": 1.0, "k0": window[0], "eta": 0.0}
    q = math.exp(-eta_min)
    k0 = window[0]
    amp = max(mag[k] / q ** (k - k0) for k in window)
    return {"empty": False, "stable": stable, "amp": amp, "q": q, "k0": k0, "eta": eta_min}


def _geom_l1(env, k_from):
    if env["empty"] or env["amp"] == 0.0:
        return 0.0
    if env["q"] >= 1.0:
        return math.inf
    return env["amp"] * env["q"] ** (k_from - env["k0"]) / (1.0 - env["q"])


def _geom_k2(env, k_from):
    if env["empty"] or env["amp"] == 0.0:
        return 0.0
    if env["q"] >= 1.0:
        return math.inf
    rho = env["q"] * env["q"]
    shift = k_from - env["k0"]
    return env["amp"] ** 2 * rho ** shift * _sum_shift_squares(k_from, rho)


def _geom_l2(env, k_from):
    if env["empty"] or env["amp"] == 0.0:
        return 0.0
    if env["q"] >= 1.0:
        return math.inf
    rho = env["q"] * env["q"]
    return env["amp"] ** 2 * rho ** (k_from - env["k0"]) / (1.0 - rho)


def _logdet(beta, m_min, shape, tau_inf):
    hess, lip, gap = shape
    if not (m_min > 0.0 and gap > 0.0 and lip >= 0.0):
        return math.inf
    dw = lip / m_min * tau_inf
    if dw >= gap:
        return math.inf
    nu_scale = beta / (2.0 * math.pi)
    j0 = max(1.0, math.ceil(nu_scale * math.sqrt(2.0 * abs(hess) / m_min)))
    low = (2.0 * j0) / gap
    inv_sq = math.pi ** 2 / 6.0 if j0 <= 1.0 else 1.0 / (j0 - 1.0)
    high = 4.0 * nu_scale * nu_scale * inv_sq
    return (low + high) * dw / (1.0 - dw / gap)


def tail_bound(coeff, beta, masses, shape):
    """coeff is (k_count, n_dof). Returns a dict of the majorant."""
    coeff = np.asarray(coeff, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    k_count, d = coeff.shape
    if d != masses.shape[0] or beta <= 0.0 or k_count < 2:
        return {"eta": 0.0, "ratio": 1.0, "stable": False, "coeff_l1": math.inf,
                "kinetic": math.inf, "action": math.inf, "logdet": math.inf,
                "ln_kappa": math.inf}
    eta = math.inf
    stable = True
    coeff_l1 = 0.0
    coeff_linf = 0.0
    kinetic = 0.0
    l2_time = 0.0
    pi = math.pi
    for a in range(d):
        env = _envelope(np.abs(coeff[:, a]))
        if env["empty"]:
            continue
        stable = stable and env["stable"]
        eta = min(eta, env["eta"])
        l1 = _geom_l1(env, k_count)
        coeff_l1 += l1
        coeff_linf = max(coeff_linf, l1)
        kinetic += masses[a] * (pi * pi / beta) * _geom_k2(env, k_count)
        l2_time += (beta / 2.0) * _geom_l2(env, k_count)
    if not math.isfinite(eta):
        eta = 0.0
        stable = False
    hess = abs(shape[0])
    action = kinetic + 0.5 * hess * l2_time
    logdet = _logdet(beta, float(np.min(masses)), shape, coeff_linf)
    finite = stable and math.isfinite(action) and math.isfinite(logdet)
    return {
        "eta": eta,
        "ratio": math.exp(-eta),
        "stable": finite,
        "coeff_l1": coeff_l1,
        "kinetic": kinetic,
        "action": action,
        "logdet": logdet,
        "ln_kappa": action + 0.5 * logdet,
    }


def truncation_allows_stop(bound, tol):
    """The blind rule: the majorant is stable and its move in ln κ is at most tol.

    This is the Python twin of `bounds::truncation_allows_stop`. It does not
    consult a reference rate.
    """
    return bool(bound["stable"] and bound["ln_kappa"] <= tol)


def first_certified_count(coeff, beta, masses, shape, tol):
    """Smallest prefix of `coeff` whose tail majorant allows the stop.

    `coeff` is `(K, dof)`, modes already in hand. The count walks by one
    mode, the same rule as `bounds::first_certified_count`. Returns `None`
    when no prefix certifies.
    """
    coeff = np.asarray(coeff, dtype=np.float64)
    k = 8
    while k <= coeff.shape[0]:
        bound = tail_bound(coeff[:k], beta, masses, shape)
        if truncation_allows_stop(bound, tol):
            return int(k)
        k += 1
    return None


def optional_mapped_stop(coeff_of, alphas, beta, masses, shape, tol):
    """Certified cosine stop over the uniform angle and any mapped basis.

    `coeff_of(α)` is the cosine series of one orbit in that basis. `α = 0`
    is the uniform angle and must be allowed to compete, so the chosen
    count is never worse than uniform. The stop does not read a reference
    rate. Returns `(α, k, bound)` or `None`.
    """
    best = None
    for alpha in alphas:
        alpha = float(alpha)
        if alpha < 0.0:
            continue
        coeff = np.asarray(coeff_of(alpha), dtype=np.float64)
        k = 8
        bound = None
        while k <= coeff.shape[0]:
            bound = tail_bound(coeff[:k], beta, masses, shape)
            if truncation_allows_stop(bound, tol):
                break
            k += 1
        else:
            continue
        if best is None or k < best[0] or (k == best[0] and alpha < best[1]):
            best = (int(k), alpha, bound)
    if best is None:
        return None
    return best[1], best[0], best[2]


def blind_decision(coeff, beta, masses, tol):
    """True stops on the majorant. False keeps doubling under it.
    None leaves the successive-action test in charge.
    """
    if not _BLIND or _SHAPE is None:
        return None
    bound = tail_bound(coeff, beta, masses, _SHAPE)
    if not bound["stable"]:
        return None
    return truncation_allows_stop(bound, tol)
