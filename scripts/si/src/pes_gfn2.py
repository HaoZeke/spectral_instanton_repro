"""GFN2-xTB energies, gradients, and analytic Hessians of malonaldehyde.

The surface is the one the malonaldehyde bead ladder used, so that the
spectral factor and the bead enclosure share it: dxtb 0.4.0 with scf_mode
full and the libcint integrals, the simple mixer at damping 0.3, SCF stops
of 1e-11 on the energy and on the density, at most 300 SCF cycles, and one
thread. The Hessian is the Jacobian of the autograd gradient, symmetrized.

A batched dxtb call does not reproduce the electronic energies of single
calls on the same geometries to the precision the action needs, so every
geometry is its own call, made as the ladder makes it. The geometries of
one evaluate call are shared among one worker process per available core,
each on one thread. Repeated calls on one geometry return identical values
in a worker and in this process; between the two, on geometries within
0.01 bohr of the saddle, energies agree to 1.1e-14 hartree and gradients
to 1.5e-11 hartree/bohr.
"""
import multiprocessing
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

SADDLE = Path(__file__).resolve().parents[1] / "data" / "malo_saddle.npz"
SYMBOLS = ("O", "C", "C", "C", "O", "H", "H", "H", "H")
ZNUM = {"H": 1, "C": 6, "O": 8}
# Electron masses per dalton and the standard atomic weights of the ladder.
AMU = 1822.8885
MASS = {"H": 1.00794 * AMU, "C": 12.0107 * AMU, "O": 15.9994 * AMU}
MASSES = np.repeat([MASS[s] for s in SYMBOLS], 3).astype(np.float64)
DIM = MASSES.size
SCF_ATOL = 1e-11
SCF_MAXITER = 300
SCF_DAMP = 0.3
WORKERS = len(os.sched_getaffinity(0))

_CALC = []
_POOL = []


def _torch():
    import torch

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    return torch


def _calculator():
    if not _CALC:
        import dxtb

        torch = _torch()
        opts = {
            "scf_mode": "full",
            "int_driver": "libcint",
            "f_atol": SCF_ATOL,
            "x_atol": SCF_ATOL,
            "maxiter": SCF_MAXITER,
            "mixer": "simple",
            "damp": SCF_DAMP,
            "force_convergence": True,
            "verbosity": 0,
        }
        numbers = torch.tensor([ZNUM[s] for s in SYMBOLS])
        _CALC.append(dxtb.calculators.GFN2Calculator(numbers, opts=opts, dtype=torch.float64))
    return _CALC[0]


def _one(x, deriv):
    torch = _torch()
    calc = _calculator()
    calc.reset()
    pos = torch.tensor(x.reshape(-1, 3), dtype=torch.float64, requires_grad=True)
    energy = calc.get_energy(pos)
    e = float(energy.detach().reshape(-1)[0])
    if deriv == 0:
        return e, None, None
    grad, = torch.autograd.grad(energy.sum(), pos, create_graph=deriv > 1)
    g = grad.detach().reshape(-1).numpy().copy()
    if deriv == 1:
        return e, g, None
    flat = grad.reshape(-1)
    h = np.empty((DIM, DIM))
    for a in range(DIM):
        col, = torch.autograd.grad(flat[a], pos, retain_graph=a + 1 < DIM)
        h[a] = col.detach().reshape(-1).numpy()
    return e, g, 0.5 * (h + h.T)


def _pool():
    if not _POOL:
        _POOL.append(multiprocessing.get_context("spawn").Pool(WORKERS, initializer=_torch))
    return _POOL[0]


def evaluate(xs, deriv):
    """Energies, and gradients and Hessians up to order deriv, of the rows of xs."""
    xs = np.atleast_2d(np.asarray(xs, dtype=np.float64)).reshape(-1, DIM)
    if xs.shape[0] == 1 or WORKERS == 1:
        parts = [_one(row, deriv) for row in xs]
    else:
        parts = _pool().starmap(_one, [(row, deriv) for row in xs], chunksize=1)
    e = np.array([p[0] for p in parts])
    g = np.array([p[1] for p in parts]) if deriv >= 1 else None
    h = np.array([p[2] for p in parts]) if deriv >= 2 else None
    return e, g, h


def saddle():
    """Geometry in bohr, energy and Hessian of the saddle every ring of the ladder uses.

    The saddle is the dxtb saddle of data/records/stationary.json. Its Hessian
    is the stored one, not a rebuild, so that the spectral factor and the bead
    enclosure share the sinh sum of the saddle.
    """
    z = np.load(SADDLE)
    return z["saddle_x"].astype(np.float64), float(z["saddle_e"]), z["saddle_h"].astype(np.float64)


def versions():
    import dxtb
    import tad_libcint
    import torch

    return {"dxtb": dxtb.__version__, "torch": torch.__version__,
            "tad_libcint": tad_libcint.__version__, "workers": WORKERS}
