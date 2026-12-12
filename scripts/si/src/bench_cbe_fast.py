"""Spectral H + CH4 at 150 K and 300 K on the analytic gradient.

The force is the NDER=1 Cartesian gradient left in DGSCART. Hessians are
central differences of that gradient at HESS_STEP. Each run starts from the
saddle geometry and energy alone: it builds the saddle Hessian, finds the
instanton with orbit.find_instanton, and scores it once at the window the
search accepts. The reference factors are read from data/h2h-analytic.json.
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
from pes_cbe import HESS_STEP, MASSES, energies, evaluate, hessians  # noqa: E402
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
from stats import bootstrap_median  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SADDLE = REPO / "records/scripts/si/data/cbe_saddle.npz"
OUT = REPO / "results" / "checks" / "cbe-analytic.json"
REFERENCE = REPO / "records" / "data" / "h2h-analytic.json"
TEMPERATURES = (150.0, 300.0)
RUNS = 11


def score_at(coeff, beta, counter, x_ts, e_ts, h_ts, nq, surface=evaluate):
    kinetic, b_int = kinetic_integrals(coeff, beta, MASSES)
    phase = 0.5 * math.log(2.0 * math.pi * b_int)
    w, x = fluctuation_samples(coeff, beta, MASSES, surface, counter, nq)
    e = energies(x)
    counter.energy += x.shape[0]
    action = float(np.sum(e - e_ts) * (beta / x.shape[0]) + kinetic)
    info = ts_terms(x_ts, h_ts, MASSES, beta)
    m_atom = MASSES.reshape(6, 3)[:, 0]
    i_avg = np.zeros((3, 3))
    for frame in x:
        i_avg += _inertia(frame, m_atom)
    i_avg /= x.shape[0]
    _, log_i_ts, _ = _eckart_basis(x_ts, MASSES)
    log_rot = 0.5 * (float(np.linalg.slogdet(i_avg)[1]) - log_i_ts)
    # Six rigid motions and the time translation of the orbit.
    h = hill_log_ratio(w, beta, 7)
    logk = h["raw"] + phase + log_rot + info["log_2sinh"] - action
    cutoff = h["cutoff"] or {}
    return {
        "log_kappa": logk,
        "kappa": float(math.exp(logk)),
        "action": action,
        "phase": phase,
        "b_int": b_int,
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
    }


def score(coeff, beta, counter, x_ts, e_ts, h_ts, surface=evaluate):
    """Hill score, with the sample count doubled until the window search finds a window."""
    nq = fluctuation_nq(coeff.shape[0])
    while True:
        try:
            return score_at(coeff, beta, counter, x_ts, e_ts, h_ts, nq, surface), nq
        except SamplesTooCoarse:
            nq *= 2


def run(temperature, derivative_scale=1.0):
    def surface(x, deriv):
        e, g, h = evaluate(x, deriv)
        if g is not None:
            g = derivative_scale * g
        if h is not None:
            h = derivative_scale * h
        return e, g, h

    counter = CallCounter()
    t0 = time.perf_counter()
    z = np.load(SADDLE)
    x_ts, e_ts = z["x"], float(z["e"])
    h_ts = derivative_scale * hessians(x_ts[None, :], step=HESS_STEP, force="analytic")[0]
    counter.add(1, 2)
    mode, _ = imaginary_mode(h_ts, MASSES)
    beta = 1.0 / (KB_DEFAULT * temperature)
    coeff, _, path = find_instanton(x_ts, e_ts, h_ts, mode, MASSES, beta, surface, counter,
                                    action_tolerance())
    scored, nq = score(coeff, beta, counter, x_ts, e_ts, h_ts, surface)
    return coeff, path, {
        "wall_seconds": time.perf_counter() - t0,
        "calls": counter.as_dict(),
        "cosine_modes": int(coeff.shape[0]),
        "nq": int(nq),
        "score": scored,
    }


def pack(runs, path, reference):
    walls = [r["wall_seconds"] for r in runs]
    score0 = runs[0]["score"]
    assert all(r["score"]["kappa"] == score0["kappa"] for r in runs)
    return {
        "runs": runs,
        "path": path,
        "wall_time": bootstrap_median(walls),
        "calls": runs[0]["calls"],
        "score": score0,
        "modes": score0["modes"],
        "third_order": score0["third_order"],
        "cutoff_bound": score0["cutoff_bound"],
        "cutoff_test_met": score0["cutoff_test_met"],
        "det_seconds": bootstrap_median([r["score"]["det_seconds"] for r in runs]),
        "tail_seconds": bootstrap_median([r["score"]["tail_seconds"] for r in runs]),
        "relative_to_analytic_ladder": score0["kappa"] / reference["kappa_mid"] - 1.0,
    }


def main():
    OUT.parent.mkdir(exist_ok=True, parents=True)
    host = begin()
    reference = json.loads(REFERENCE.read_text())["reference"]
    out = {"host": host, "command": "python3 scripts/si/src/bench_cbe_fast.py",
           "force": "analytic", "hessian": "central difference of the analytic gradient",
           "hessian_step_bohr": HESS_STEP, "reference": reference}
    for temperature in TEMPERATURES:
        key = str(int(temperature))
        runs = []
        for i in range(RUNS):
            coeff, path, rec = run(temperature)
            runs.append(rec)
            print(f"T {key} run {i} {rec['wall_seconds']:.3f} s hessians {rec['calls']['hessian']} "
                  f"kappa {rec['score']['kappa']!r} K {rec['cosine_modes']} J {rec['score']['modes']}",
                  flush=True)
        out["t" + key] = pack(runs, path, reference[key])
        np.save(OUT.parent / f"orbit-cbe{key}-k{coeff.shape[0]}.npy", coeff)
        OUT.write_text(json.dumps(out, indent=2) + "\n")
    finish(out["host"])
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for temperature in TEMPERATURES:
        rec = out["t" + str(int(temperature))]
        print(f"T {temperature:g} median {rec['wall_time']['median']:.4f} s "
              f"rel {rec['relative_to_analytic_ladder']:+.3e}")


if __name__ == "__main__":
    main()
