"""Periodic finite-difference Hill matrix that drops the smallest eigenvalue.

This is the baseline the projected Schur complement is compared with. The
matrix is the standard second-difference discretization of -d²/dτ² + W on
a uniform periodic grid. Its determinant ratio against the same grid with
W = ω_ref² drops whichever eigenvalue has the smallest magnitude. At low
temperature that eigenvalue is the negative separation mode, not the
translational zero mode.
"""

from __future__ import annotations

import numpy as np


def fd_spectrum(curvature, beta, omega_ref, n):
    tau = np.linspace(0.0, float(beta), int(n), endpoint=False)
    dt = float(beta) / int(n)
    w = np.asarray(curvature(tau), dtype=float)
    diag = 2.0 / dt**2 + w
    off = -1.0 / dt**2
    # Eigenvalues of a symmetric circulant tridiagonal-plus-corners via a
    # dense matrix. N is kept moderate; this baseline is not the stable method.
    mat = np.zeros((n, n))
    idx = np.arange(n)
    mat[idx, idx] = diag
    mat[idx, (idx + 1) % n] = off
    mat[idx, (idx - 1) % n] = off
    evals = np.linalg.eigvalsh(mat)
    ref = np.empty(n)
    # Symbol of the second-difference operator: (2 - 2 cos(2π k / N)) / dt² + ω².
    k = np.arange(n)
    symbol = (2.0 - 2.0 * np.cos(2.0 * np.pi * k / n)) / dt**2 + omega_ref**2
    ref[:] = symbol
    ref.sort()
    return tau, evals, ref


def drop_smallest_ratio(curvature, beta, omega_ref, n):
    _tau, evals, ref = fd_spectrum(curvature, beta, omega_ref, n)
    order = np.argsort(np.abs(evals))
    dropped = float(evals[order[0]])
    kept = np.delete(evals, order[0])
    # Drop the reference's constant mode ω_ref², which is the lowest symbol,
    # so both products have N-1 factors. This is the usual "remove one mode
    # from each" finite-difference ratio; it is not the Forman normalization.
    ref_kept = ref[1:]
    if np.any(kept == 0.0) or np.any(ref_kept == 0.0):
        log_abs = np.nan
        sign = 0
    else:
        log_abs = float(np.sum(np.log(np.abs(kept)) - np.log(np.abs(ref_kept))))
        sign = int(np.prod(np.sign(kept)) * np.prod(np.sign(ref_kept)))
    n_neg = int(np.sum(evals < -1e-8))
    return {
        "method": "finite_difference_drop_smallest",
        "n": int(n),
        "dropped_eigenvalue": dropped,
        "smallest_two": [float(evals[order[0]]), float(evals[order[1]])],
        "log_abs_ratio_matched_count": log_abs,
        "sign": sign,
        "n_negative": n_neg,
        "n_curvature_samples": int(n),
    }
