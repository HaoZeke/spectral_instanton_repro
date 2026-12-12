"""Stark–Werner F + H2.

The Fortran is fetched into build/pes and checksummed. The shared library
is built there. Cartesian derivatives are the chain rule through the three
distances, so a rigid motion is a numerical zero of the Hessian.
"""
import ctypes
import math
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_LIB = _ROOT / "build" / "pes" / "libfh2sw.so"


class SurfaceOffline(RuntimeError):
    """The Stark–Werner archive could not be contacted."""


def archive_failure_is_offline(returncode, message):
    """True only when the host itself could not be reached.

    Curl 6, 7, and 28 are name resolution, connection, and timeout. An HTTP
    status, including 404 and 500, is a reached server and is not offline.
    """
    if int(returncode) in (6, 7, 28):
        return True
    text = (message or "").lower()
    if "unreachable" in text or "could not resolve" in text or "failed to connect" in text:
        return True
    if "timed out" in text or "timeout" in text:
        return True
    return False
_AMU = 1822.8885
_PAIRS = ((0, 1), (1, 2), (0, 2))


def _library():
    if not _LIB.exists():
        raise FileNotFoundError("Run pixi run snakemake --cores 1 stark_werner first")
    lib = ctypes.CDLL(str(_LIB))
    fn = lib.fh2_sw_energy
    fn.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double),
    ]
    fn.restype = None
    return fn


def _raw(fn, a, b, c):
    if min(a, b, c) < 0.4:
        return 5.0
    out = ctypes.c_double()
    fn(float(a), float(b), float(c), ctypes.byref(out))
    return float(out.value)


def _distance_derivatives(fn, q, step=1.0e-5):
    """Energy, gradient and Hessian in the three bond lengths."""
    q = np.asarray(q, dtype=np.float64)

    def energy(z):
        return _raw(fn, z[0], z[1], z[2])

    value = energy(q)
    grad = np.zeros(3)
    hess = np.zeros((3, 3))
    # Four-point rule. A two-point step of this size leaves a projected
    # residual at the force-noise floor of the cold continuation.
    for i in range(3):
        step_i = np.zeros(3)
        step_i[i] = step
        grad[i] = (
            -energy(q + 2.0 * step_i) + 8.0 * energy(q + step_i)
            - 8.0 * energy(q - step_i) + energy(q - 2.0 * step_i)
        ) / (12.0 * step)
    for i in range(3):
        step_i = np.zeros(3)
        step_i[i] = step
        gp = np.zeros(3)
        gm = np.zeros(3)
        for j in range(3):
            step_j = np.zeros(3)
            step_j[j] = step
            gp[j] = (energy(q + step_i + step_j) - energy(q + step_i - step_j)) / (2.0 * step)
            gm[j] = (energy(q - step_i + step_j) - energy(q - step_i - step_j)) / (2.0 * step)
        hess[:, i] = (gp - gm) / (2.0 * step)
    return value, grad, 0.5 * (hess + hess.T)


def _bonds(xyz):
    out = []
    for i, j in _PAIRS:
        diff = xyz[j] - xyz[i]
        dist = float(np.linalg.norm(diff))
        unit = diff / dist
        out.append((i, j, dist, unit))
    return out


def _cartesian(fn, row):
    """Energy, gradient and Hessian of one geometry from the distance derivatives."""
    xyz = np.asarray(row, dtype=np.float64).reshape(3, 3)
    bonds = _bonds(xyz)
    q = np.array([bond[2] for bond in bonds])
    energy, grad_r, hess_r = _distance_derivatives(fn, q)
    grad = np.zeros(9)
    hess = np.zeros((9, 9))
    for a, (i, j, dist, unit) in enumerate(bonds):
        grad[3 * i: 3 * i + 3] -= grad_r[a] * unit
        grad[3 * j: 3 * j + 3] += grad_r[a] * unit
        tangent = (np.eye(3) - np.outer(unit, unit)) / dist
        for p, sign_p in ((i, -1.0), (j, 1.0)):
            for s, sign_s in ((i, -1.0), (j, 1.0)):
                block = grad_r[a] * sign_p * sign_s * (tangent if p == s else -tangent)
                hess[3 * p: 3 * p + 3, 3 * s: 3 * s + 3] += block
        for b, (k, ell, _dist_b, unit_b) in enumerate(bonds):
            coef = hess_r[a, b]
            for p, sign_p in ((i, -1.0), (j, 1.0)):
                for s, sign_s in ((k, -1.0), (ell, 1.0)):
                    hess[3 * p: 3 * p + 3, 3 * s: 3 * s + 3] += (
                        coef * sign_p * sign_s * np.outer(unit, unit_b)
                    )
    return energy, grad, 0.5 * (hess + hess.T)


def _place(q):
    r01, r12, r02 = (float(v) for v in q)
    attacked = np.array([0.0, 0.0, r01])
    cosine = (r01 ** 2 + r02 ** 2 - r12 ** 2) / (2.0 * r01 * r02)
    angle = math.acos(float(np.clip(cosine, -1.0, 1.0)))
    far = np.array([r02 * math.sin(angle), 0.0, r02 * math.cos(angle)])
    return np.concatenate([np.zeros(3), attacked, far])


def _refine_saddle(fn):
    """Newton in the three bond lengths, started from the bent seeds."""
    seeds = (np.array([2.91, 1.46, 2.65]), np.array([3.00, 1.45, 4.45]))
    best = None
    for seed in seeds:
        q = np.array(seed, dtype=np.float64)
        for _ in range(25):
            _e, grad, hess = _distance_derivatives(fn, q)
            if np.max(np.abs(grad)) < 1.0e-10:
                break
            step = np.linalg.lstsq(hess, grad, rcond=1.0e-10)[0]
            norm = float(np.linalg.norm(step))
            if norm > 0.05:
                step *= 0.05 / norm
            trial = q - step
            if np.min(trial) < 0.8:
                break
            q = trial
        energy = _distance_derivatives(fn, q)[0]
        if best is None or energy < best[0]:
            best = (energy, q.copy())
    return best[1]


def stark_werner_fh2():
    """Potential, bent saddle and separated minimum for F + H2.

    The barrier above F + H2 is the literature bent saddle, about 1.54 kcal/mol.
    """
    fn = _library()

    def pes(x, deriv):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        energy = np.empty(len(x))
        gradient = np.zeros_like(x) if deriv >= 1 else None
        hessian = np.empty((len(x), x.shape[1], x.shape[1])) if deriv >= 2 else None
        for n, row in enumerate(x):
            e_n, g_n, h_n = _cartesian(fn, row)
            energy[n] = e_n
            if deriv >= 1:
                gradient[n] = g_n
            if deriv >= 2:
                hessian[n] = h_n
        if deriv < 1:
            return energy, None, None
        if deriv < 2:
            return energy, gradient, None
        return energy, gradient, hessian

    q = _refine_saddle(fn)
    x_ts = _place(q)
    e_ts, _g, h_ts = _cartesian(fn, x_ts)
    masses = np.repeat(np.array([18.998, 1.00784, 1.00784]) * _AMU, 3)
    # F + H2, the molecule at its equilibrium bond and the atom 20 bohr away.
    bond = 1.4001305031114941
    x_min = np.zeros(9)
    x_min[3] = 20.0
    x_min[6] = 20.0 + bond
    e_min, _gm, h_min = _cartesian(fn, x_min)
    return {
        "pes": pes,
        "saddle": {"x": x_ts, "energy": float(e_ts), "hessian": h_ts, "masses": masses},
        "minima": [{"x": x_min, "energy": float(e_min), "hessian": h_min, "masses": masses}],
        "masses": masses,
        "bonds": tuple(float(v) for v in q),
    }
