"""CBE CH4+H surface from the i-PI 3.3.1 driver (pes/ch52008.f).

PREPOT sets DATA NDER /1/, so ch4hpot_inter leaves the analytic Cartesian
gradient in DGSCART. That gradient is the force used here. The driver force,
a 1e-5 Bohr central difference of the energy, is available separately.
Hessians are central differences of the analytic gradient.
"""
import ctypes
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[3] / "build" / "pes"
AMU = 1822.8885
# i-PI Elements.mass_list, electron masses. Order H, C, H, H, H, H as in ch4h.xyz.
_M_ATOM = np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]) * AMU
MASSES = np.repeat(_M_ATOM, 3)
ANGSTROM_TO_BOHR = 1.8897261258369282
# The i-PI Fortran driver differentiates the energy at fddx = 1e-5 Bohr
# (drivers/f90/driver.f90). Every Hessian in this comparison uses that same
# step, so the spectral factor and the i-PI factor are discretisations of
# one surface. The central-difference balance (12*eps)^(1/3) is 1.4e-5 Bohr
# for a unit atomic potential; the driver step sits on that balance.
DRIVER_STEP = 1e-5
HESS_STEP = DRIVER_STEP

_LIB = None


def library():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(HERE / "libcbe.so"))
        lib.cbe_init.restype = None
        lib.cbe_energies.restype = None
        lib.cbe_eval.restype = None
        null = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(1)
        saved2 = os.dup(2)
        os.dup2(null, 1)
        os.dup2(null, 2)
        lib.cbe_init()
        os.dup2(saved, 1)
        os.dup2(saved2, 2)
        os.close(saved)
        os.close(saved2)
        os.close(null)
        _LIB = lib
    return _LIB


def _eval(x, mode):
    """x (n, 18), mode 0/1/2 -> energy (n,), gradient (n, 18)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
    xf = np.asfortranarray(x.T)
    e = np.zeros(x.shape[0], dtype=np.float64)
    g = np.zeros((18, x.shape[0]), dtype=np.float64, order="F")
    library().cbe_eval(
        ctypes.c_int(x.shape[0]),
        xf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(mode),
    )
    return e, np.ascontiguousarray(g.T)


def energies(x):
    """x (n, 18) -> energies (n,)."""
    e, _ = _eval(x, 0)
    return e


def gradients(x):
    """Analytic NDER=1 Cartesian gradient. x (n, 18) -> (n, 18)."""
    _, g = _eval(x, 1)
    return g


def driver_gradients(x):
    """i-PI driver force: 1e-5 Bohr central difference of the energy."""
    _, g = _eval(x, 2)
    return g


def hessians(x, step=HESS_STEP, force="analytic"):
    """Central differences of the chosen force. x (n, 18) -> (n, 18, 18)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
    n, d = x.shape
    eye = np.eye(d)
    shifts = np.concatenate([eye, -eye], axis=0) * step
    pts = (x[:, None, :] + shifts[None, :, :]).reshape(-1, d)
    mode = 1 if force == "analytic" else 2
    gdisp = _eval(pts, mode)[1].reshape(n, 2, d, d)
    h = (gdisp[:, 0] - gdisp[:, 1]) / (2.0 * step)
    return 0.5 * (h + np.transpose(h, (0, 2, 1)))


def evaluate(x, deriv, step=None, force="analytic"):
    """x (n, 18). deriv 0, 1 or 2. Returns e, g or None, h or None.

    force='analytic' is the NDER=1 gradient. force='driver' is the 1e-5
    energy difference. Hessians differentiate whichever force was requested.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 18)
    mode = 1 if force == "analytic" else 2
    if deriv < 1:
        e, _ = _eval(x, 0)
        return e, None, None
    e, g = _eval(x, mode)
    if deriv < 2:
        return e, g, None
    h = hessians(x, HESS_STEP if step is None else step, force=force)
    return e, g, h
