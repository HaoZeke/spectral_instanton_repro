"""Spectral malonaldehyde at 100 K on GFN2-xTB, from the saddle alone.

The procedure is that of bench_cbe_fast.py. The run takes the geometry,
energy and Hessian of the saddle that every ring of the bead ladder uses,
checks the gradient there, finds the instanton with orbit.find_instanton,
and scores it once at the window the search accepts.
It is one run on one thread, on the surface of the bead ladder that the
factor is judged against (data/records/kappa-bound.json). After the timed
run the factor is also evaluated at every window the search tried; those
evaluations are not part of the wall time or the call counts.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from hill import SamplesTooCoarse, action_tolerance, hill_log_ratio  # noqa: E402
from hoststamp import begin, finish  # noqa: E402
from orbit import find_instanton, fluctuation_nq  # noqa: E402
from pes_gfn2 import MASSES, SYMBOLS, evaluate, saddle, versions  # noqa: E402
from spectral import (  # noqa: E402
    KB_DEFAULT,
    CallCounter,
    _eckart_basis,
    _inertia,
    fluctuation_samples,
    imaginary_mode,
    kinetic_integrals,
    ts_terms,
)

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "malo-spectral.json"
TEMPERATURE = 100.0
# Six rigid motions and the time translation of the orbit.
ZERO_MODES = 7


def score_at(coeff, beta, pes, counter, x_ts, e_ts, h_ts, nq):
    kinetic, b_int = kinetic_integrals(coeff, beta, MASSES)
    phase = 0.5 * math.log(2.0 * math.pi * b_int)
    w, x = fluctuation_samples(coeff, beta, MASSES, pes, counter, nq)
    e, _, _ = pes(x, 0)
    counter.add(x.shape[0], 0)
    action = float(np.sum(e - e_ts) * (beta / x.shape[0]) + kinetic)
    info = ts_terms(x_ts, h_ts, MASSES, beta)
    m_atom = MASSES.reshape(-1, 3)[:, 0]
    i_avg = sum(_inertia(frame, m_atom) for frame in x) / x.shape[0]
    _, log_i_ts, _ = _eckart_basis(x_ts, MASSES)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    h = hill_log_ratio(w, beta, ZERO_MODES)
    constant = phase + log_rot + info["log_2sinh"] - action
    cutoff = h["cutoff"] or {}
    return {
        "log_kappa": h["raw"] + constant,
        "kappa": float(math.exp(h["raw"] + constant)),
        "action": action,
        "phase": phase,
        "b_int": b_int,
        "log_rot": log_rot,
        "log_2sinh": info["log_2sinh"],
        "raw": h["raw"],
        "modes": h["modes"],
        "third_order": h["third_order"],
        "cutoff_bound": cutoff.get("bound"),
        "cutoff_tolerance": cutoff.get("tolerance"),
        "cutoff_test_met": cutoff.get("test_met"),
        "cutoff_tried": cutoff.get("tried"),
        "det_seconds": h["det_seconds"],
        "tail_seconds": h["tail_seconds"],
        "solver": h["solver"],
    }, w, constant


def score(coeff, beta, pes, counter, x_ts, e_ts, h_ts):
    """Hill score, with the sample count doubled until the window search finds a window."""
    nq = fluctuation_nq(coeff.shape[0])
    while True:
        try:
            return (*score_at(coeff, beta, pes, counter, x_ts, e_ts, h_ts, nq), nq)
        except SamplesTooCoarse:
            nq *= 2


def reporting(t0):
    """evaluate, with one line on stderr for each call."""
    def pes(xs, deriv):
        out = evaluate(xs, deriv)
        print(f"{time.perf_counter() - t0:9.1f} s  geometries {np.atleast_2d(xs).shape[0]:5d}  "
              f"order {deriv}", file=sys.stderr, flush=True)
        return out
    return pes


def main():
    host = begin()
    counter = CallCounter()
    t0 = time.perf_counter()
    pes = reporting(t0)
    x_ts, e_ts, h_ts = saddle()
    e, g, _ = pes(x_ts[None, :], 1)
    counter.add(1, 1)
    mode, _ = imaginary_mode(h_ts, MASSES)
    beta = 1.0 / (KB_DEFAULT * TEMPERATURE)
    coeff, _, path = find_instanton(x_ts, e_ts, h_ts, mode, MASSES, beta, pes, counter,
                                    action_tolerance())
    scored, w, constant, nq = score(coeff, beta, pes, counter, x_ts, e_ts, h_ts)
    wall = time.perf_counter() - t0
    calls = counter.as_dict()
    windows = []
    for J in sorted({t["modes"] for t in scored["cutoff_tried"] or []} | {scored["modes"]}):
        hj = hill_log_ratio(w, beta, ZERO_MODES, modes=J)
        windows.append({"modes": J, "log_kappa": hj["raw"] + constant,
                        "kappa": float(math.exp(hj["raw"] + constant)),
                        "third_order": hj["third_order"]})
    out = {
        "host": host,
        "command": "python3 scripts/si/src/run_malo.py",
        "surface": "GFN2-xTB, dxtb, analytic Hessian; settings of scripts/si/src/pes_gfn2.py",
        "engines": versions(),
        "symbols": list(SYMBOLS),
        "temperature_K": TEMPERATURE,
        "beta": beta,
        "saddle": {"energy": e_ts, "energy_on_surface_minus_stored": float(e[0]) - e_ts,
                   "max_gradient": float(np.max(np.abs(g[0]))),
                   "hessian": "stored, scripts/si/data/malo_saddle.npz"},
        "path": path,
        "wall_seconds": wall,
        "calls": calls,
        "cosine_modes": int(coeff.shape[0]),
        "nq": int(nq),
        "score": scored,
        "windows": windows,
    }
    finish(out["host"])
    np.save(REPO / "data" / f"orbit-malo100-k{coeff.shape[0]}.npy", coeff)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wall {wall:.1f} s hessians {calls['hessian']} K {coeff.shape[0]} J {scored['modes']} "
          f"kappa {scored['kappa']!r}", flush=True)


if __name__ == "__main__":
    main()
