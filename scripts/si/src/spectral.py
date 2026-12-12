"""Spectral instanton: cosine (half-orbit Chebyshev) Newton and ring-polymer kappa.

The closed bounce is
    x_a(tau) = sum_{k=0}^{K-1} c_{k a} cos(2 pi k tau / beta).
Stationarity is the Fourier-Galerkin condition on m x'' = grad V, solved by a
bordered Newton method in the coefficient vector. The tunneling factor is the
N -> infinity limit of the ring-polymer expression: the fluctuation piece is
the Hill determinant in src/hill.py.
"""
import math

import numpy as np

from cc_galerkin import orthonormal_span

# k_B in Hartree per kelvin, the kelvin unit of i-PI 3.3.1 (ipi/utils/units.py),
# so that every method here and i-PI work at the same beta.
KB_DEFAULT = 3.1668152e-6


class CallCounter:
    def __init__(self):
        self.energy = 0
        self.gradient = 0
        self.hessian = 0

    def add(self, n, deriv):
        self.energy += n
        if deriv >= 1:
            self.gradient += n
        if deriv >= 2:
            self.hessian += n

    def as_dict(self):
        return {"energy": self.energy, "gradient": self.gradient, "hessian": self.hessian}


def cosine_path(coeff, beta, tau):
    """coeff (K, d), tau (nq,) -> x (nq, d), velocity (nq, d)."""
    k = np.arange(coeff.shape[0])
    omega = 2.0 * math.pi / beta
    phase = omega * np.outer(tau, k)
    cos = np.cos(phase)
    sin = np.sin(phase)
    x = cos @ coeff
    vel = sin @ (-(omega * k)[:, None] * coeff)
    return x, vel


def kinetic_integrals(coeff, beta, masses):
    """Exact int (V-free) kinetic pieces for a cosine series. masses (d,)."""
    k = np.arange(1, coeff.shape[0])
    omega = 2.0 * math.pi / beta
    amp = coeff[1:]
    # int_0^beta xdot_a^2 d tau = sum_k (omega k)^2 c^2 * (beta/2)
    integ = (beta / 2.0) * np.sum((omega * k)[:, None] ** 2 * amp**2, axis=0)
    b_int = float(np.sum(masses * integ))
    kinetic = 0.5 * b_int
    return kinetic, b_int


def _unique_fold(x):
    """Geometries on a uniform grid with x(beta-tau)=x(tau). Return unique rows and multiplicities."""
    nq = x.shape[0]
    half = nq // 2
    idx = np.arange(half + 1)
    mult = np.full(half + 1, 2.0)
    mult[0] = 1.0
    mult[-1] = 1.0
    return x[idx], idx, mult


def _scatter_fold(unique_values, nq):
    """Map values on unique half-grid points back to the full uniform grid."""
    half = nq // 2
    full = np.empty((nq,) + unique_values.shape[1:], dtype=unique_values.dtype)
    full[: half + 1] = unique_values
    # point j and nq-j, j=1..half-1
    if half > 1:
        full[half + 1 :] = unique_values[half - 1 : 0 : -1]
    return full


def _eckart_basis(x, masses):
    """x (d,), masses (d,). Returns Q (d, rank), log det I, eigenvalues of I."""
    nat = x.size // 3
    xr = x.reshape(nat, 3)
    m = masses.reshape(nat, 3)[:, 0]
    com = np.sum(m[:, None] * xr, axis=0) / np.sum(m)
    r = xr - com
    inertia = np.einsum("a,ai,aj->ij", m, r, r)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    ieval, ivec = np.linalg.eigh(0.5 * (inertia + inertia.T))
    directions = np.zeros((x.size, 6))
    root = np.sqrt(m)
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        directions[:, k] = (root[:, None] * e).reshape(-1)
        directions[:, 3 + k] = (root[:, None] * np.cross(ivec[:, k], r)).reshape(-1)
    q = orthonormal_span(directions)
    log_i = float(np.sum(np.log(np.abs(ieval[ieval > 0])))) if np.any(ieval > 0) else 0.0
    return q, log_i, ieval


def pes_null_space(hw):
    """Orthonormal mass-weighted directions whose curvature is a numerical zero.

    The floor is 1e-5 of the largest |eigenvalue|. Translations and rotations
    about the centre of mass, built with the atomic masses, lie in this space
    when the potential is invariant under them. A column-by-column Rayleigh
    test misses a null vector that is a combination of those generators, and
    it also misses a flat internal direction. The nullity is the count.
    """
    hw = 0.5 * (np.asarray(hw, dtype=np.float64) + np.asarray(hw, dtype=np.float64).T)
    ev, evec = np.linalg.eigh(hw)
    scale = float(np.max(np.abs(ev))) if ev.size else 0.0
    floor = 1.0e-5 * scale
    keep = np.abs(ev) <= floor
    if not np.any(keep):
        return np.zeros((hw.shape[0], 0)), float(floor)
    return evec[:, keep], float(floor)


def ts_terms(x_ts, h_ts, masses, beta):
    _q_rigid, log_i, _ = _eckart_basis(x_ts, masses)
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * h_ts * inv[None, :]
    hw = 0.5 * (hw + hw.T)
    q, _floor = pes_null_space(hw)
    if q.shape[1]:
        p = np.eye(hw.shape[0]) - q @ q.T
        hw = p @ hw @ p
    ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
    # the rank projection produces exact zeros; drop the smallest |ev| of that count
    order = np.argsort(np.abs(ev))
    n_ext = q.shape[1]
    vib = np.delete(ev, order[:n_ext])
    vib = np.sort(vib)
    # imaginary mode is the most negative remaining
    stable = vib[1:]
    freqs = np.sqrt(np.abs(stable))
    log_2sinh = float(np.sum(np.log(2.0 * np.sinh(0.5 * beta * freqs))))
    return {
        "log_det_I": log_i,
        "log_2sinh": log_2sinh,
        "unstable": float(vib[0]),
        "n_external": n_ext,
    }


def fluctuation_samples(coeff, beta, masses, pes, counter, nq):
    tau = np.arange(nq) * beta / nq
    x, _ = cosine_path(coeff, beta, tau)
    uniq, _, _ = _unique_fold(x)
    _, _, h_u = pes(uniq, 2)
    counter.add(uniq.shape[0], 2)
    h = _scatter_fold(h_u, nq)
    inv = 1.0 / np.sqrt(masses)
    w = inv[None, :, None] * h * inv[None, None, :]
    return w, x


def _inertia(frame, m_atom):
    nat = m_atom.size
    xr = frame.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * xr, axis=0) / np.sum(m_atom)
    r = xr - com
    inertia = np.einsum("a,ai,aj->ij", m_atom, r, r)
    return np.eye(3) * np.trace(inertia) - inertia


def initial_coefficients(x_ts, mode, masses, beta, amplitude, k_max):
    """Saddle plus one cosine of the given amplitude along the Cartesian unit vector mode."""
    coeff = np.zeros((k_max, x_ts.size))
    coeff[0] = x_ts
    if k_max > 1:
        coeff[1] = amplitude * mode
    return coeff


def imaginary_mode(h_ts, masses):
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * h_ts * inv[None, :]
    ev, vec = np.linalg.eigh(0.5 * (hw + hw.T))
    # most negative mass-weighted curvature, back to Cartesian
    cart = vec[:, 0] * inv
    cart /= np.linalg.norm(cart)
    return cart, float(ev[0])
