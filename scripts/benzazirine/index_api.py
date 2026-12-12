"""Importable index guard for the benzazirine bead continuation.

The pilot's continuation fell onto an index-zero minimum of the bead action.
`guard_step` is the check it calls after each accepted bead Hessian: the
first call locks the index, and a later call raises IndexLost when the
negative count changes. Projectors are the phase mode and any rigid motion
the bead solver has already built.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "si" / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from algo_index import IndexLost, IndexTracker, morse_index  # noqa: E402


def guard_step(hessian, projectors=None, tracker=None, expected=1):
    """Observe one bead Hessian. Returns the index report.

    `tracker` is kept by the caller across the continuation. Omit it to
    start a new guard locked at `expected` (the instanton is index one).
    """
    if tracker is None:
        tracker = IndexTracker(expected=expected)
    elif tracker.expected is None and expected is not None:
        tracker.expected = int(expected)
    report = tracker.observe(hessian, projectors)
    report["tracker"] = tracker
    return report


__all__ = ["IndexLost", "IndexTracker", "guard_step", "morse_index"]
