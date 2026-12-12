"""Potentials for the continuation: an Eckart family, collinear H + H2, and H + CH4.

The solvers take a potential, a saddle and the minima. These constructors
only build that data.
"""
import math
from pathlib import Path

import numpy as np

from spectral import KB_DEFAULT

# Morse parameters of H2 and a Sato parameter, in hartree and bohr.
# The barrier this surface produces is found by the saddle search; it is not
# taken from a tabulated rate.
_H2_WELL = 0.17446
_H2_RE = 1.40083
_H2_BETA = 1.027
_H2_SATO = 0.132
_AMU = 1822.8885
_H_MASS = 1.00794 * _AMU


def closed_log_kappa(alpha, b):
    """Leading instanton log κ of the symmetric Eckart barrier."""
    return math.log(2.0 * math.sqrt(math.pi * alpha / b)) + alpha * (b - 1.0) ** 2 / b


def eckart_problem(beta_c, v0=1.0, mass=1.0):
    """V = v0 sech^2(x/a) with the unstable frequency 2π/β_c.

    The opacity in the closed formula is v0 β_c. The minima are the
    asymptotic ends of the barrier.
    """
    beta_c = float(beta_c)
    v0 = float(v0)
    mass = float(mass)
    omega = 2.0 * math.pi / beta_c
    a = math.sqrt(2.0 * v0 / (mass * omega ** 2))
    alpha = v0 * beta_c

    def pes(x, deriv):
        x = np.asarray(x, dtype=np.float64)
        u = x[:, 0] / a
        sech2 = 1.0 / np.cosh(u) ** 2
        tanh = np.tanh(u)
        energy = v0 * sech2
        gradient = hessian = None
        if deriv >= 1:
            gradient = ((-2.0 * v0 / a) * sech2 * tanh)[:, None]
        if deriv >= 2:
            hessian = (2.0 * v0 * sech2 * (3.0 * tanh ** 2 - 1.0) / a ** 2)[:, None, None]
        return energy, gradient, hessian

    curvature = -mass * omega ** 2
    saddle = {
        "x": np.zeros(1),
        "energy": v0,
        "hessian": np.array([[curvature]]),
    }
    far = 40.0 * a
    ends = []
    for sign in (-1.0, 1.0):
        point = np.array([sign * far])
        energy, _, hessian = pes(point[None, :], 2)
        ends.append({"x": point, "energy": float(energy[0]), "hessian": hessian[0]})
    return {
        "pes": pes,
        "saddle": saddle,
        "minima": ends,
        "masses": np.array([mass]),
        "alpha": alpha,
        "a": a,
        "beta_c": beta_c,
    }


def eckart_kelvin(t_crossover, v0=1.0, mass=1.0):
    """The same barrier with the crossover placed at a temperature in kelvin."""
    beta_c = 1.0 / (KB_DEFAULT * float(t_crossover))
    built = eckart_problem(beta_c, v0=v0, mass=mass)
    built["t_crossover"] = float(t_crossover)
    return built


def _leps_pairs(r_ab, r_bc, r_ac):
    delta = _H2_SATO

    def singlet(r):
        x = math.exp(-_H2_BETA * (r - _H2_RE))
        return _H2_WELL / (1.0 + delta) * (x * x - 2.0 * x)

    def triplet(r):
        x = math.exp(-_H2_BETA * (r - _H2_RE))
        return _H2_WELL / (1.0 - delta) * (x * x + 2.0 * x)

    def qj(r):
        e1, e3 = singlet(r), triplet(r)
        return 0.5 * (e1 + e3), 0.5 * (e1 - e3)

    q_ab, j_ab = qj(r_ab)
    q_bc, j_bc = qj(r_bc)
    q_ac, j_ac = qj(r_ac)
    exchange = math.sqrt(
        j_ab ** 2 + j_bc ** 2 + j_ac ** 2 - j_ab * j_bc - j_bc * j_ac - j_ac * j_ab)
    return q_ab + q_bc + q_ac - exchange


def _atom_vectors(x):
    """Bond vectors of three atoms stored as nine Cartesian coordinates."""
    r = np.asarray(x, dtype=np.float64).reshape(3, 3)
    return (r[1] - r[0], r[2] - r[1], r[2] - r[0])


def _leps_energy(point):
    return _leps_pairs(*(float(np.linalg.norm(v)) for v in _atom_vectors(point)))


def _pair_derivatives(r):
    """Singlet/triplet Morse Q, J and their derivatives with respect to r."""
    delta = _H2_SATO
    x = math.exp(-_H2_BETA * (r - _H2_RE))
    dx = -_H2_BETA * x
    e1 = _H2_WELL / (1.0 + delta) * (x * x - 2.0 * x)
    e3 = _H2_WELL / (1.0 - delta) * (x * x + 2.0 * x)
    de1 = _H2_WELL / (1.0 + delta) * (2.0 * x - 2.0) * dx
    de3 = _H2_WELL / (1.0 - delta) * (2.0 * x + 2.0) * dx
    return 0.5 * (e1 + e3), 0.5 * (e1 - e3), 0.5 * (de1 + de3), 0.5 * (de1 - de3)


def _leps_gradient(x, step=1e-5):
    """Analytic Cartesian gradient of the three-atom LEPS surface."""
    del step
    vecs = _atom_vectors(x)
    dists = [float(np.linalg.norm(v)) for v in vecs]
    js = []
    d_r = []
    for dist in dists:
        _q, j, dq, dj = _pair_derivatives(dist)
        js.append(j)
        d_r.append((dq, dj))
    exchange = (
        js[0] ** 2 + js[1] ** 2 + js[2] ** 2
        - js[0] * js[1] - js[1] * js[2] - js[2] * js[0]
    )
    root = math.sqrt(max(exchange, 0.0))
    ds_dj = (
        2.0 * js[0] - js[1] - js[2],
        2.0 * js[1] - js[0] - js[2],
        2.0 * js[2] - js[0] - js[1],
    )
    slopes = []
    for (dq, dj), ds in zip(d_r, ds_dj):
        slopes.append(dq - (0.5 / root) * ds * dj if root > 0.0 else dq)
    gradient = np.zeros((3, 3))
    for vec, (i, j), slope in zip(vecs, ((0, 1), (1, 2), (0, 2)), slopes):
        unit = vec / np.linalg.norm(vec)
        gradient[i] -= slope * unit
        gradient[j] += slope * unit
    return gradient.reshape(-1)


def _pair_second(r):
    """Q, J and their first two radial derivatives. `r` may be an array."""
    delta = _H2_SATO
    beta = _H2_BETA
    x = np.exp(-beta * (r - _H2_RE))
    dx = -beta * x
    d2x = beta * beta * x
    c1 = _H2_WELL / (1.0 + delta)
    c3 = _H2_WELL / (1.0 - delta)
    e1 = c1 * (x * x - 2.0 * x)
    e3 = c3 * (x * x + 2.0 * x)
    de1 = c1 * (2.0 * x - 2.0) * dx
    de3 = c3 * (2.0 * x + 2.0) * dx
    d2e1 = c1 * (2.0 * dx * dx + (2.0 * x - 2.0) * d2x)
    d2e3 = c3 * (2.0 * dx * dx + (2.0 * x + 2.0) * d2x)
    return (
        0.5 * (e1 + e3),
        0.5 * (e1 - e3),
        0.5 * (de1 + de3),
        0.5 * (de1 - de3),
        0.5 * (d2e1 + d2e3),
        0.5 * (d2e1 - d2e3),
    )


_LEPS_PAIRS = ((0, 1), (1, 2), (0, 2))


def _leps_batch(x):
    """Energy, Cartesian gradient and Hessian of a batch of LEPS geometries.

    `x` is (n, 9). The Hessian is analytic. A finite-difference Hessian of
    nine gradients per geometry is what made a cold H+H2 step stall.
    """
    coords = np.asarray(x, dtype=np.float64).reshape(-1, 3, 3)
    n = coords.shape[0]
    vecs = []
    dists = []
    for a, b in _LEPS_PAIRS:
        difference = coords[:, b] - coords[:, a]
        vecs.append(difference)
        dists.append(np.linalg.norm(difference, axis=1))
    dist = np.stack(dists, axis=0)
    q, j, dq, dj, d2q, d2j = _pair_second(dist)
    j1, j2, j3 = j
    exchange = j1 * j1 + j2 * j2 + j3 * j3 - j1 * j2 - j2 * j3 - j3 * j1
    root = np.sqrt(np.maximum(exchange, 0.0))
    safe = np.maximum(root, 1.0e-14)
    alive = root > 1.0e-14
    u = np.stack((2.0 * j1 - j2 - j3, 2.0 * j2 - j1 - j3, 2.0 * j3 - j1 - j2), axis=0)
    slope = np.where(alive, u / (2.0 * safe), 0.0)
    du = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    d2_exchange = du[:, :, None] / (2.0 * safe) - slope[:, None, :] * slope[None, :, :] / safe
    d2_exchange = np.where(alive, d2_exchange, 0.0)
    d_radius = dq - slope * dj
    d2_radius = -d2_exchange * dj[:, None, :] * dj[None, :, :]
    for pair in range(3):
        d2_radius[pair, pair] += d2q[pair] - slope[pair] * d2j[pair]
    energy = np.sum(q, axis=0) - root
    gradient = np.zeros((n, 3, 3))
    hessian = np.zeros((n, 9, 9))
    eye = np.eye(3)
    for pair, (atom_a, atom_b) in enumerate(_LEPS_PAIRS):
        length = np.maximum(dist[pair], 1.0e-14)
        unit = vecs[pair] / length[:, None]
        outer = unit[:, :, None] * unit[:, None, :]
        projector = (eye - outer) / length[:, None, None]
        first = d_radius[pair]
        second = d2_radius[pair, pair]
        block = first[:, None, None] * projector + second[:, None, None] * outer
        ia, ib = 3 * atom_a, 3 * atom_b
        hessian[:, ia:ia + 3, ia:ia + 3] += block
        hessian[:, ib:ib + 3, ib:ib + 3] += block
        hessian[:, ia:ia + 3, ib:ib + 3] -= block
        hessian[:, ib:ib + 3, ia:ia + 3] -= block
        gradient[:, atom_a] -= first[:, None] * unit
        gradient[:, atom_b] += first[:, None] * unit
    for left in range(3):
        for right in range(3):
            if left == right:
                continue
            atom_la, atom_lb = _LEPS_PAIRS[left]
            atom_ra, atom_rb = _LEPS_PAIRS[right]
            unit_l = vecs[left] / np.maximum(dist[left], 1.0e-14)[:, None]
            unit_r = vecs[right] / np.maximum(dist[right], 1.0e-14)[:, None]
            couple = d2_radius[left, right]
            for atom_l, sign_l, unit in (
                (atom_la, -1.0, unit_l),
                (atom_lb, 1.0, unit_l),
            ):
                for atom_r, sign_r, unit2 in (
                    (atom_ra, -1.0, unit_r),
                    (atom_rb, 1.0, unit_r),
                ):
                    outer = sign_l * sign_r * unit[:, :, None] * unit2[:, None, :]
                    il, ir = 3 * atom_l, 3 * atom_r
                    hessian[:, il:il + 3, ir:ir + 3] += couple[:, None, None] * outer
    hessian = 0.5 * (hessian + np.swapaxes(hessian, 1, 2))
    return energy, gradient.reshape(n, 9), hessian


def _leps_hessian(x, step=1e-5):
    del step
    _energy, _gradient, hessian = _leps_batch(np.asarray(x, dtype=np.float64).reshape(1, -1))
    return hessian[0]


def _collinear(positions):
    """Nine Cartesian coordinates, atoms on the x axis."""
    out = np.zeros(9)
    out[0], out[3], out[6] = positions
    return out


def leps_h2(saddle_bond=None):
    """LEPS H + H2 in Cartesian coordinates, collinear at the saddle.

    The saddle is the symmetric collinear point at which the bond-length
    gradient vanishes. The minima are H2 at its Morse length with the third
    hydrogen far along the line. Three translations and the rotations are
    the rigid kernel the index tracker removes.
    """
    if saddle_bond is None:
        bond = _H2_RE * 1.2

        def grad_bond(r):
            gradient = _leps_gradient(_collinear((-r, 0.0, r)))
            return float(-gradient[0] + gradient[6])

        lo, hi = 1.5, 3.2
        f_lo, f_hi = grad_bond(lo), grad_bond(hi)
        if f_lo * f_hi > 0.0:
            raise RuntimeError("LEPS saddle bracket did not change sign")
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if grad_bond(mid) * f_lo > 0.0:
                lo, f_lo = mid, grad_bond(mid)
            else:
                hi = mid
        saddle_bond = 0.5 * (lo + hi)
    x_ts = _collinear((-saddle_bond, 0.0, saddle_bond))
    e_ts = _leps_energy(x_ts)
    g_ts = _leps_gradient(x_ts)
    h_ts = _leps_hessian(x_ts)
    # Reactant: H2 at re, the third atom 8 bohr away on the right.
    x_min = _collinear((-8.0, -8.0 + _H2_RE, saddle_bond + 6.0))
    e_min = _leps_energy(x_min)
    h_min = _leps_hessian(x_min)

    def pes(x, deriv):
        energy, gradient, hessian = _leps_batch(x)
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            return energy, gradient, None
        return energy, gradient, hessian

    masses = np.full(9, _H_MASS)
    return {
        "pes": pes,
        "saddle": {
            "x": x_ts, "energy": float(e_ts), "hessian": h_ts,
            "gradient": g_ts, "masses": masses,
        },
        "minima": [{"x": x_min, "energy": float(e_min), "hessian": h_min, "masses": masses}],
        "masses": masses,
        "bond": float(saddle_bond),
    }


# Whitlock–Muckerman LEPS for F + H2, hartree and bohr. The three curves
# are the public Morse parameters; the surface is the London formula.
_FH2_HH = {"de": 0.17451914, "re": 1.4019877, "ae": 1.0277, "s": 0.106}
_FH2_FH = {"de": 0.225138, "re": 1.732879, "ae": 1.1742, "s": 0.167}


def _fh2_coulomb_exchange(distance, curve):
    expo = np.clip(-curve["ae"] * (distance - curve["re"]), -80.0, 80.0)
    t = np.exp(expo)
    den = 4.0 * (1.0 + curve["s"])
    de = curve["de"]
    coulomb = de * ((3.0 + curve["s"]) * t * t - (2.0 + 6.0 * curve["s"]) * t) / den
    exchange = de * ((1.0 + 3.0 * curve["s"]) * t * t - (6.0 + 2.0 * curve["s"]) * t) / den
    return coulomb, exchange


def _fh2_energy(points):
    """London energy of F–H–H. `points` is (n, 9) Cartesian bohr."""
    xyz = np.atleast_2d(np.asarray(points, dtype=np.float64)).reshape(-1, 3, 3)
    pairs = ((0, 1, _FH2_FH), (1, 2, _FH2_HH), (0, 2, _FH2_FH))
    coulomb = np.zeros(xyz.shape[0])
    exchange = []
    for i, j, curve in pairs:
        dist = np.linalg.norm(xyz[:, i, :] - xyz[:, j, :], axis=1)
        q_value, j_value = _fh2_coulomb_exchange(dist, curve)
        coulomb = coulomb + q_value
        exchange.append(j_value)
    j_ab, j_bc, j_ac = exchange
    half = 0.5 * ((j_ab - j_bc) ** 2 + (j_bc - j_ac) ** 2 + (j_ac - j_ab) ** 2)
    return coulomb - np.sqrt(np.maximum(half, 0.0))


def leps_fh2():
    """F + H2 LEPS. `rate` sees only the potential, the saddle and the minima.

    Fluorine is atom 0. The saddle is the collinear index-1 point of this
    surface. The reactant is FH with the spare hydrogen far along the line.
    """
    def energy_of(r_fh, r_hh):
        x = np.zeros(9)
        x[0] = 0.0
        x[3] = r_fh
        x[6] = r_fh + r_hh
        return float(_fh2_energy(x[None, :])[0])

    def grad_bonds(r_fh, r_hh):
        step = 1.0e-5
        return np.array([
            (energy_of(r_fh + step, r_hh) - energy_of(r_fh - step, r_hh)) / (2.0 * step),
            (energy_of(r_fh, r_hh + step) - energy_of(r_fh, r_hh - step)) / (2.0 * step),
        ])

    r_fh, r_hh = 2.6, 1.5
    for _ in range(40):
        g = grad_bonds(r_fh, r_hh)
        if np.max(np.abs(g)) < 1.0e-10:
            break
        step = 1.0e-4
        hess = np.zeros((2, 2))
        for i, (df, dh) in enumerate(((step, 0.0), (0.0, step))):
            hess[:, i] = (grad_bonds(r_fh + df, r_hh + dh) - grad_bonds(r_fh - df, r_hh - dh)) / (2.0 * step)
        try:
            delta = np.linalg.solve(hess, g)
        except np.linalg.LinAlgError:
            break
        r_fh -= float(delta[0])
        r_hh -= float(delta[1])
        r_fh = float(np.clip(r_fh, 1.6, 4.0))
        r_hh = float(np.clip(r_hh, 1.1, 3.0))
    x_ts = np.zeros(9)
    x_ts[3] = r_fh
    x_ts[6] = r_fh + r_hh
    # Reactant: FH at its Morse length, the other hydrogen 8 bohr to the right.
    x_min = np.zeros(9)
    x_min[3] = _FH2_FH["re"]
    x_min[6] = _FH2_FH["re"] + 8.0

    def pes(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        energy = _fh2_energy(x)
        if deriv < 1:
            return energy, None, None
        step = 1.0e-5
        gradient = np.zeros_like(x)
        for i in range(x.shape[1]):
            plus, minus = x.copy(), x.copy()
            plus[:, i] += step
            minus[:, i] -= step
            gradient[:, i] = (_fh2_energy(plus) - _fh2_energy(minus)) / (2.0 * step)
        if deriv < 2:
            return energy, gradient, None
        hessian = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
        for i in range(x.shape[1]):
            plus, minus = x.copy(), x.copy()
            plus[:, i] += step
            minus[:, i] -= step
            hessian[:, :, i] = (
                # gradient of the shifted geometry, one more difference
                np.stack([
                    (_fh2_energy(_shift(plus, j, step)) - _fh2_energy(_shift(plus, j, -step))) / (2.0 * step)
                    for j in range(x.shape[1])
                ], axis=1)
                - np.stack([
                    (_fh2_energy(_shift(minus, j, step)) - _fh2_energy(_shift(minus, j, -step))) / (2.0 * step)
                    for j in range(x.shape[1])
                ], axis=1)
            ) / (2.0 * step)
        return energy, gradient, hessian

    def _shift(geom, index, delta):
        out = geom.copy()
        out[:, index] += delta
        return out

    # Hessian at the stationary points, once. The batch wrapper above is for the orbit.
    def _hess(point):
        _e, _g, h = pes(point[None, :], 2)
        return h[0]

    masses = np.concatenate([
        np.full(3, 18.998 * _AMU),
        np.full(6, _H_MASS),
    ])
    h_ts = _hess(x_ts)
    h_min = _hess(x_min)
    e_ts = float(_fh2_energy(x_ts[None, :])[0])
    e_min = float(_fh2_energy(x_min[None, :])[0])
    return {
        "pes": pes,
        "saddle": {"x": x_ts, "energy": e_ts, "hessian": h_ts, "masses": masses},
        "minima": [{"x": x_min, "energy": e_min, "hessian": h_min, "masses": masses}],
        "masses": masses,
        "bonds": (float(r_fh), float(r_hh)),
    }


def cbe_hch4():
    """H + CH4 on the analytic CBE gradient. The saddle geometry is the stored one."""
    from pes_cbe import HESS_STEP, MASSES, evaluate, hessians

    path = Path(__file__).resolve().parents[1] / "data" / "cbe_saddle.npz"
    stored = np.load(path)
    x_ts = np.asarray(stored["x"], dtype=np.float64)
    e_ts = float(stored["e"])
    h_ts = hessians(x_ts[None, :], step=HESS_STEP, force="analytic")[0]

    def pes(x, deriv):
        return evaluate(x, deriv)

    return {
        "pes": pes,
        "saddle": {"x": x_ts, "energy": e_ts, "hessian": h_ts},
        "minima": [],
        "masses": MASSES.copy(),
    }
