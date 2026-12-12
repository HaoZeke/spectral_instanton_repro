"""Separation quadrature for a periodic bead orbit.

Python twin of `crates/generic-pes-rate/src/separation.rs`. The only inputs
are the orbit and an action. `J = √B / 2` is the bead norm of the tangent
`∂q/∂δ = ±½ q̇`. The domain is the half-maximum gap between the two speed
peaks. Panels split until the trapezoid and the piecewise-linear integral
agree to `1e-4`.
"""
from __future__ import annotations

import math

import numpy as np

TWO_RULE = 1.0e-4


def peak_velocity_signs(beads, n, dof, peaks):
    """Velocity of the reaction coordinate at the first two speed peaks."""
    beads = np.asarray(beads, dtype=np.float64).reshape(n, dof)
    axis = int(np.argmax(np.max(np.abs(beads - beads[0]), axis=0)))
    signs = []
    for peak in list(peaks)[:2]:
        i = int(peak) % n
        vel = beads[(i + 1) % n] - beads[(i - 1) % n]
        signs.append(float(vel[axis]))
    return signs


def is_separation_mode(eigenvalue, nq, velocity_at_peaks):
    """A kink–antikink zero, not a rigid symmetry.

    The eigenvalue sits on the bead scale 1/nq², and the mode velocity has
    opposite sign on the two speed peaks. Omitting it, or replacing it by
    ½ ln|λ|, is not the collective coordinate.
    """
    peaks = [float(v) for v in velocity_at_peaks]
    if len(peaks) < 2 or peaks[0] * peaks[1] >= 0.0:
        return False
    scale = 1.0 / float(max(int(nq), 1) ** 2)
    magnitude = abs(float(eigenvalue))
    return scale * 1.0e-4 <= magnitude <= scale * 1.0e2


def collective_separation_log(j_norm, exp_integral):
    """ln(J / √(2π)) + ln ∫ exp(−ΔS) dτ_sep.

    `J` is ‖∂q/∂τ_sep‖. The integral is over the separation, without a
    Gaussian ½ ln|λ| and without dropping the mode for being small.
    """
    return math.log(float(j_norm) / math.sqrt(2.0 * math.pi)) + math.log(float(exp_integral))


def separation_log_factor(eigenvalue, in_product, weight, phase):
    """Log weight of the separation integral.

    When the soft eigenvalue is still inside the fluctuation product, its
    Gaussian ½ ln|λ| is taken back out. That term is not kept, and the mode
    is not dropped as a symmetry. The rate uses `weight`.
    """
    factor = float(weight) - float(phase)
    if in_product:
        factor += 0.5 * math.log(max(abs(float(eigenvalue)), 1.0e-300))
    return factor


def dwell_jacobian(beads, n, dof, beta, masses=None):
    """`√(B/2)`, one half of the kinetic norm, for a single flat dwell.

    `B = ∫ m q̇² dτ`. The collective coordinate is integrated once, so the
    Jacobian is the half-period norm rather than `√B / 2`.
    """
    beads = np.asarray(beads, dtype=np.float64).reshape(n, dof)
    if masses is None:
        masses = np.ones(dof)
    masses = np.asarray(masses, dtype=np.float64)
    beta_n = beta / n
    kinetic = 0.0
    for t in range(n):
        dq = beads[(t + 1) % n] - beads[t]
        kinetic += float(np.dot(masses, dq * dq))
    metric = kinetic / beta_n
    return math.sqrt(max(metric, 0.0) / 2.0)


def tangent_jacobian(beads, n, dof, beta, masses=None):
    """`√B / 2`, `B = ∫ Σ m q̇² dτ`. Unit masses recover the unweighted bead norm."""
    beads = np.asarray(beads, dtype=np.float64).reshape(n, dof)
    if masses is None:
        masses = np.ones(dof)
    masses = np.asarray(masses, dtype=np.float64)
    beta_n = beta / n
    b = 0.0
    for t in range(n):
        dq = beads[(t + 1) % n] - beads[t]
        b += float(np.dot(masses, dq * dq))
    return 0.5 * math.sqrt(b / beta_n)


def _panel_integral(h, j0, j1, s0, s1):
    e0 = math.exp(-s0)
    e1 = math.exp(-s1)
    trap = 0.5 * (j0 * e0 + j1 * e1) * h
    a = s1 - s0
    b = j1 - j0
    if abs(a) < 1.0e-10:
        exact = h * e0 * (j0 + 0.5 * b)
    else:
        integ = (1.0 - math.exp(-a)) / a
        integ_t = (1.0 - math.exp(-a) * (1.0 + a)) / (a * a)
        exact = h * e0 * (j0 * integ + b * integ_t)
    return trap, exact


def integrate_table(samples):
    """Trapezoid and linear-interpolant weights, both minus `½ ln(2π)`."""
    trap = 0.0
    exact = 0.0
    for i in range(len(samples) - 1):
        h = samples[i + 1][0] - samples[i][0]
        if h <= 0.0:
            continue
        t, e = _panel_integral(h, samples[i][2], samples[i + 1][2], samples[i][1], samples[i + 1][1])
        trap += t
        exact += e

    def ln(z):
        return math.log(max(z, 1.0e-300)) - 0.5 * math.log(2.0 * math.pi)

    return ln(trap), ln(exact)


def _weights(deltas, ds, js):
    samples = list(zip(deltas, ds, js))
    return integrate_table(samples)


def _speeds(beads, n, dof, beta, masses=None):
    beads = np.asarray(beads, dtype=np.float64).reshape(n, dof)
    if masses is None:
        masses = np.ones(dof)
    masses = np.asarray(masses, dtype=np.float64)
    sp = np.empty(n)
    scale = n / beta
    for t in range(n):
        dq = beads[(t + 1) % n] - beads[t]
        sp[t] = math.sqrt(float(np.dot(masses, dq * dq))) * scale
    return sp


def _two_peaks(speed):
    n = speed.size
    peak = float(np.max(speed)) if n else 0.0
    peak = max(peak, 1.0e-30)
    tops = []
    for t in range(n):
        prev = n - 1 if t == 0 else t - 1
        nxt = (t + 1) % n
        if speed[t] >= speed[prev] and speed[t] > speed[nxt] and speed[t] > 0.2 * peak:
            tops.append((t, float(speed[t])))
    tops.sort(key=lambda item: -item[1])
    if len(tops) < 2:
        return 0, n // 2
    a, b = tops[0][0], tops[1][0]
    return (a, b) if a <= b else (b, a)


def _half_width(speed, center, n, beta, frac):
    peak = max(float(speed[center]), 1.0e-30)
    k = 1
    while k < n // 4 and max(speed[(center + k) % n], speed[(center + n - k) % n]) > frac * peak:
        k += 1
    return k * beta / n


def _signs(n, i1, i2):
    signs = np.ones(n)
    for t in range(n):
        d0 = min(abs(t - i1), n - abs(t - i1))
        d1 = min(abs(t - i2), n - abs(t - i2))
        signs[t] = 1.0 if d0 <= d1 else -1.0
    return signs


def _sample_at(beads, n, dof, beta, tau):
    beads = np.asarray(beads, dtype=np.float64).reshape(n, dof)
    u = math.fmod(tau, beta)
    if u < 0.0:
        u += beta
    u = u / beta * n
    i0 = int(math.floor(u)) % n
    f = u - math.floor(u)
    i1 = (i0 + 1) % n
    return beads[i0] * (1.0 - f) + beads[i1] * f


def _warp(beads, n, dof, beta, signs, delta):
    out = np.empty(n * dof)
    for t in range(n):
        tau = t * beta / n
        u = tau - 0.5 * delta * signs[t]
        x = _sample_at(beads, n, dof, beta, u)
        out[t * dof:(t + 1) * dof] = x
    return out


def _chord_jacobians(paths, deltas, n, dof, beta, masses=None):
    if masses is None:
        masses = np.ones(dof)
    masses = np.asarray(masses, dtype=np.float64)
    beta_n = beta / n
    j = np.empty(len(paths))
    for i in range(len(paths)):
        k = i + 1 if i + 1 < len(paths) else i - 1
        h = max(abs(deltas[k] - deltas[i]), 1.0e-30)
        dq = ((paths[k] - paths[i]) / h).reshape(n, dof)
        mu = float(np.sum(masses * np.sum(dq * dq, axis=0)))
        j[i] = math.sqrt(mu * beta_n)
    return j


def separation_quadrature(beads, n, dof, beta, panels, action, masses=None, half_period=False):
    """Half-maximum separation integral of `action` along `beads`.

    `beads` is row-major, `n` beads of `dof` coordinates. `action` is the
    ring action of a path in that layout. `masses` is the diagonal metric;
    omitting it is the unit-mass case.
    """
    beads = np.asarray(beads, dtype=np.float64).reshape(-1)
    if masses is None:
        masses = np.ones(dof)
    masses = np.asarray(masses, dtype=np.float64)
    speed = _speeds(beads, n, dof, beta, masses)
    i1, i2 = _two_peaks(speed)
    w1 = _half_width(speed, i1, n, beta, 0.5)
    w2 = _half_width(speed, i2, n, beta, 0.5)
    c1 = i1 * beta / n
    c2 = i2 * beta / n
    d12 = math.fmod(c2 - c1, beta)
    if d12 < 0.0:
        d12 += beta
    d21 = beta - d12
    step = beta / n
    delta_hi = max(d12 - w1 - w2, step)
    delta_lo = -max(d21 - w1 - w2, step)
    if half_period:
        # One dwell, from its inner edge to half a period. The return
        # trip is the same orbit and is not integrated again.
        sigma_lo = min(abs(delta_lo), abs(delta_hi))
        if sigma_lo >= 0.5 * beta:
            sigma_lo = 0.0
        delta_lo = sigma_lo
        delta_hi = 0.5 * beta
    signs = _signs(n, i1, i2)
    s0 = float(action(beads))
    j0 = tangent_jacobian(beads, n, dof, beta, masses)
    deltas = []
    ds = []
    js = []
    paths = []

    def push(delta):
        q = _warp(beads, n, dof, beta, signs, delta)
        s = float(action(q))
        j = tangent_jacobian(q, n, dof, beta, masses)
        deltas.append(delta)
        ds.append(s - s0)
        js.append(j)
        paths.append(q)

    n_base = max(int(panels), 4)
    for i in range(n_base + 1):
        push(delta_lo + (delta_hi - delta_lo) * i / n_base)
    end_shift = 1.0
    for _ in range(48):
        t0, l0 = _weights(deltas, ds, js)
        if abs(t0 - l0) < TWO_RULE:
            end_shift = abs(t0 - l0)
            break
        worst = -1.0
        which = 0
        for i in range(len(deltas) - 1):
            h = deltas[i + 1] - deltas[i]
            trap, exact = _panel_integral(h, js[i], js[i + 1], ds[i], ds[i + 1])
            gap = abs(trap - exact)
            if gap >= worst:
                worst = gap
                which = i
        mid = 0.5 * (deltas[which] + deltas[which + 1])
        push(mid)
        item = (deltas.pop(), ds.pop(), js.pop(), paths.pop())
        deltas.insert(which + 1, item[0])
        ds.insert(which + 1, item[1])
        js.insert(which + 1, item[2])
        paths.insert(which + 1, item[3])
        t1, l1 = _weights(deltas, ds, js)
        end_shift = max(abs(t1 - t0), abs(l1 - l0))
    trap, linear = _weights(deltas, ds, js)
    span = delta_hi - delta_lo
    exp_integral = 0.0
    for i in range(len(deltas) - 1):
        width = deltas[i + 1] - deltas[i]
        exp_integral += 0.5 * width * (math.exp(-ds[i]) + math.exp(-ds[i + 1]))
    # ‖∂q/∂τ_sep‖ at the reference separation, in the mass metric.
    eps = max(span, step) * 1.0e-3
    q_plus = _warp(beads, n, dof, beta, signs, eps)
    q_minus = _warp(beads, n, dof, beta, signs, -eps)
    dq = (q_plus - q_minus) / (2.0 * eps)
    if half_period:
        j_norm = dwell_jacobian(beads, n, dof, beta, masses)
    else:
        j_norm = math.sqrt(float(np.sum(masses * dq.reshape(n, dof) ** 2)))
    collective = collective_separation_log(max(j_norm, 1.0e-300), max(exp_integral, 1.0e-300))
    chord_j = _chord_jacobians(paths, deltas, n, dof, beta, masses)
    chord, _ = _weights(deltas, ds, chord_j)
    flat = math.log(j0 * span) - 0.5 * math.log(2.0 * math.pi)
    ring_trap, _ = _weights(deltas, ds, [j0] * len(deltas))
    return {
        "weight": trap,
        "collective": float(collective),
        "exp_integral": float(exp_integral),
        "j_norm": float(j_norm),
        "flat": flat,
        "domain": span,
        "jacobian": j0,
        "end_panel": end_shift,
        "domain_tail": abs(ring_trap - flat),
        "trap": trap,
        "linear": linear,
        "chord": chord,
        "two_rule": TWO_RULE,
    }


def separation_quadrature_mass(beads, n, dof, beta, masses, panels, action):
    """`separation_quadrature` with an explicit diagonal mass metric."""
    return separation_quadrature(beads, n, dof, beta, panels, action, masses=masses)
