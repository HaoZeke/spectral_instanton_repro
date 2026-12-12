"""Symmetric Eckart instanton: spectral Hill versus the published SCI table.

Karandashev, Xu, Meuwly, Vanicek and Richardson, Struct. Dyn. 4, 061501 (2017),
doi:10.1063/1.4996339, Table II. V(x) = V‡ sech^2(x/a), alpha(H) = 12.
The semiclassical instanton column is the analytic steepest-descent rate.
Each factor starts from the barrier top alone, by the same orbit.find_instanton
and the same Hill score as H + CH4.
"""
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

from cc_galerkin import dealias_M, potential_integral
from hill import LN_KAPPA_TARGET, SamplesTooCoarse, action_tolerance, hill_log_ratio
from hoststamp import begin, finish
from orbit import find_instanton, fluctuation_nq
from spectral import CallCounter, cosine_path, kinetic_integrals
from stats import bootstrap_median

OUT = Path(__file__).resolve().parents[3] / "data" / "eckart.json"
RUNS = 11

# Printed Table II entries. Powers of ten are the parentheses in the paper.
PUBLISHED = {
    2: {"sci": 3.50e3, "kie_sci": 5.15e1},
    4: {"sci": 3.27e12, "kie_sci": 1.03e3},
    8: {"sci": 3.62e32, "kie_sci": 4.63e3},
}
ALPHA_H = 12.0
V0 = 1.0
WIDTH = 1.0


def mass_of(alpha):
    return (alpha / math.pi) ** 2 / (2.0 * V0 * WIDTH ** 2)


def pes_factory(v0, width):
    def pes(x, deriv):
        x = np.asarray(x, dtype=np.float64)
        u = x[..., 0] / width
        sech = 1.0 / np.cosh(u)
        tanh = np.tanh(u)
        energy = v0 * sech * sech
        if deriv == 0:
            return energy, None, None
        grad = (v0 * (-2.0 / width) * sech * sech * tanh)[..., None]
        if deriv == 1:
            return energy, grad, None
        # d² sech²(x/w) / dx² = (2/w²) sech² (3 tanh² - 1)
        curv = v0 * (2.0 / width ** 2) * sech * sech * (3.0 * tanh * tanh - 1.0)
        hess = curv.reshape(x.shape[0], 1, 1)
        return energy, grad, hess

    return pes


def analytic_kappa(alpha, ratio):
    """k/k_TST from W(E) = 2 hbar alpha (1 - sqrt(E/V)) and steepest descent."""
    r = 1.0 / ratio  # beta_c / beta
    expo = -2.0 * alpha + alpha * r + alpha * ratio
    pref = (alpha * ratio) * 2.0 * math.sqrt(math.pi / alpha) * (r ** 1.5)
    log_k = math.log(pref) + expo
    return {
        "kappa": float(math.exp(log_k)),
        "log_kappa": float(log_k),
        "abbreviated_action": float(2.0 * alpha * (1.0 - r)),
    }


def spectral_once(ratio, alpha):
    t0 = time.perf_counter()
    masses = np.array([mass_of(alpha)])
    pes = pes_factory(V0, WIDTH)
    beta = ratio * alpha / V0
    counter = CallCounter()
    x_ts = np.zeros(1)
    _, _, h_top = pes(x_ts[None, :], 2)
    counter.add(1, 2)
    # The unstable direction at the barrier top is +x.
    mode = np.array([1.0])
    coeff, _, path = find_instanton(x_ts, V0, h_top[0], mode, masses, beta, pes, counter,
                                    action_tolerance())
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    action_rel = potential_integral(coeff, beta, pes, counter, V0, dealias_M(coeff.shape[0])) + kinetic
    nq = fluctuation_nq(coeff.shape[0])
    while True:
        tau = np.arange(nq) * beta / nq
        x, _ = cosine_path(coeff, beta, tau)
        _, _, hess = pes(x, 2)
        counter.add(nq, 2)
        try:
            # One zero mode, the time translation of the orbit.
            hill = hill_log_ratio(hess / masses[0], beta, 1)
            break
        except SamplesTooCoarse:
            nq *= 2
    phase = 0.5 * math.log(2.0 * math.pi * b_int)
    log_k = hill["raw"] + phase - action_rel
    return {
        "kappa": float(math.exp(log_k)),
        "log_kappa": float(log_k),
        "seconds": float(time.perf_counter() - t0),
        "calls": counter.as_dict(),
        "residual": float(path_residual(path)),
        "cosine_modes": int(coeff.shape[0]),
        "nq": int(nq),
        "hill_modes": int(hill["modes"]),
        "action_rel": float(action_rel),
        "B": float(b_int),
        "hill_raw": float(hill["raw"]),
        "beta": float(beta),
        "mass": float(masses[0]),
        "path": path,
    }


def path_residual(path):
    """Projected residual of the last Newton stage on the way to the orbit."""
    if "continuation" in path:
        return path["continuation"][-1]["stages"][-1]["residual"]
    return path["from_saddle"]["stages"][-1]["residual"]


def rel(ours, published):
    return float((ours - published) / published)


def main():
    host = begin()
    rows = []
    for ratio, pub in PUBLISHED.items():
        analytic = analytic_kappa(ALPHA_H, ratio)
        alpha_d = ALPHA_H * math.sqrt(2.0)
        # Same physical temperature: beta/beta_c scales as 1/sqrt(m).
        ratio_d = ratio / math.sqrt(2.0)
        analytic_d = analytic_kappa(alpha_d, ratio_d)
        # k_TST scales as 1/sqrt(m); the isotope ratio of TST rates is sqrt(2)
        kie_sci = (analytic["kappa"] / analytic_d["kappa"]) * math.sqrt(2.0)
        spec = spectral_once(ratio, ALPHA_H)
        spec_d = spectral_once(ratio_d, alpha_d)
        kie_spec = (spec["kappa"] / spec_d["kappa"]) * math.sqrt(2.0)
        spec_times = [spectral_once(ratio, ALPHA_H)["seconds"] for _ in range(RUNS)]
        row = {
            "system": f"Eckart alpha=12, beta/beta_c(H)={ratio}",
            "doi": "10.1063/1.4996339",
            "published_sci": pub["sci"],
            "analytic_sci": analytic["kappa"],
            "spectral": spec,
            "relative_spectral_vs_published_sci": rel(spec["kappa"], pub["sci"]),
            "relative_spectral_vs_analytic": rel(spec["kappa"], analytic["kappa"]),
            "kie_published_sci": pub["kie_sci"],
            "kie_analytic": kie_sci,
            "kie_spectral": kie_spec,
            "relative_kie_spectral_vs_published": rel(kie_spec, pub["kie_sci"]),
            "deuterium": spec_d,
            "analytic_deuterium": analytic_d["kappa"],
            "relative_deuterium_vs_analytic": rel(spec_d["kappa"], analytic_d["kappa"]),
            "spectral_time": bootstrap_median(spec_times),
        }
        rows.append(row)
        print(
            f"ratio {ratio} spectral {spec['kappa']:.6e} analytic {analytic['kappa']:.6e} "
            f"rel {row['relative_spectral_vs_analytic']:.3e} D rel {row['relative_deuterium_vs_analytic']:.3e} "
            f"K {spec['cosine_modes']} J {spec['hill_modes']} t {row['spectral_time']['median']:.4f}",
            flush=True,
        )
    payload = {
        "paper": "Karandashev, Xu, Meuwly, Vanicek, Richardson, Struct. Dyn. 4, 061501 (2017)",
        "doi": "10.1063/1.4996339",
        "table": "II",
        "potential": "V = V‡ sech^2(x/a), V‡=1, a=1, alpha(H)=12, hbar=1",
        "accuracy_target_relative": LN_KAPPA_TARGET,
        "threads": {k: os.environ.get(k, "") for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"
        )},
        "command": "python3 scripts/si/src/run_eckart.py",
        "host": finish(host),
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
