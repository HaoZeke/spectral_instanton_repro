"""Morse index of a critical point of the action.

The instanton is index one. A continuation that falls onto a minimum of the
action, the failure on the benzazirine pilot, arrives with index zero. The
tracker watches the lowest eigenvalues of the projected second variation and
refuses a step whose index is not the one it started with. The matrix can be
the cosine Jacobian or a bead-ring Hessian; only the projectors change.
"""
import numpy as np


class IndexLost(RuntimeError):
    """The negative count of the action Hessian changed."""

    def __init__(self, expected, found, lowest):
        self.expected = int(expected)
        self.found = int(found)
        self.lowest = [float(v) for v in lowest]
        super().__init__(
            f"Morse index changed from {expected} to {found}; "
            f"lowest eigenvalues {self.lowest}"
        )


def morse_index(hessian, projectors=None, n_lowest=4, zero=None):
    """Negative count after the projectors are removed, and the lowest eigenvalues.

    Each projector column is a direction that is not part of the index: a
    rigid motion, or the phase mode of a bead ring. A bordered eigenvalue that
    is only the constraint is subtracted with the column, which is the same
    count the orbit solver uses. Eigenvalues smaller than `zero` are the
    kernel and are not negative. `zero` defaults to the roundoff of the
    matrix norm.
    """
    matrix = np.asarray(hessian, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    if projectors is None or np.size(projectors) == 0:
        projectors = np.zeros((matrix.shape[0], 0))
    else:
        projectors = np.asarray(projectors, dtype=np.float64)
        if projectors.ndim == 1:
            projectors = projectors.reshape(-1, 1)
    n_rigid = int(projectors.shape[1])
    if n_rigid:
        eye = np.eye(matrix.shape[0])
        proj = eye - projectors @ projectors.T
        matrix = proj @ matrix @ proj
    scale = float(np.linalg.norm(matrix, ord=np.inf))
    if zero is None:
        zero = 1e-8 * max(1.0, scale)
    eigenvalues = np.linalg.eigvalsh(matrix)
    kernel = np.abs(eigenvalues) <= zero
    index = int(np.sum((eigenvalues < 0.0) & ~kernel))
    order = np.argsort(eigenvalues)
    lowest = eigenvalues[order[: min(n_lowest, eigenvalues.size)]]
    return {
        "index": index,
        "lowest": [float(v) for v in lowest],
        "kernel": int(np.sum(kernel)),
        "zero": float(zero),
        "n_rigid": n_rigid,
    }


class IndexTracker:
    """Remember the index of the first critical point and refuse a change."""

    def __init__(self, expected=None):
        self.expected = None if expected is None else int(expected)
        self.history = []

    def observe(self, hessian, projectors=None, n_lowest=4, zero=None):
        report = morse_index(hessian, projectors, n_lowest=n_lowest, zero=zero)
        # An index-0 critical point is a minimum of the action, not an instanton.
        if report["index"] == 0 and (self.expected is None or self.expected == 1):
            raise IndexLost(1, 0, report["lowest"])
        if self.expected is None:
            self.expected = report["index"]
        elif report["index"] != self.expected:
            raise IndexLost(self.expected, report["index"], report["lowest"])
        self.history.append(report)
        return report

    def unchanged(self):
        """True when every accepted observation has the index we locked."""
        if not self.history:
            return True
        return all(row["index"] == self.expected for row in self.history)
