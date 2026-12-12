"""Quartic double-well tunnelling splitting.

Richardson, Int. Rev. Phys. Chem. 37, 171 (2018), Table IV, reproducing
Richardson and Althorpe, J. Chem. Phys. 134, 054109 (2011), doi:10.1063/1.3530589.
V(x) = V0 (x^2/x0^2 - 1)^2, x0 = 5 sqrt(V0), hbar = m = 1.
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

from hill import LN_KAPPA_TARGET, SamplesTooCoarse, hill_log_ratio
from hoststamp import begin, finish
from stats import bootstrap_median

OUT = Path(__file__).resolve().parents[3] / "data" / "doublewell.json"
RUNS = 11
# The window search needs nq // 2 - 1 > 2 Fourier components, so nq >= 8.
NQ_START = 8

# Table IV as printed, instanton column.
PUBLISHED = [
    {"V0": 2.0, "instanton": 4.39e-8},
    {"V0": 1.0, "instanton": 3.86e-4},
    {"V0": 0.5, "instanton": 3.04e-2},
    {"V0": 0.25, "instanton": 2.27e-1},
]


def well(v0):
    x0 = 5.0 * math.sqrt(v0)
    omega2 = 8.0 * v0 / x0 ** 2
    omega = math.sqrt(omega2)
    action = (4.0 / 3.0) * x0 * math.sqrt(2.0 * v0)
    return {"x0": x0, "omega2": omega2, "omega": omega, "action": action, "V0": v0}


def splitting(phi, action):
    theta = (1.0 / phi) * math.sqrt(action / (2.0 * math.pi)) * math.exp(-action)
    return 2.0 * theta


def u_of(tau, info):
    x = info["x0"] * np.tanh(0.5 * info["omega"] * tau)
    return (4.0 * info["V0"] / info["x0"] ** 4) * (3.0 * x * x - info["x0"] ** 2)


def half_length(info):
    """Half-length L of the periodic interval, in units of 1/omega.

    The kink curvature is u = omega^2 - (3 omega^2 / 2) sech^2(omega tau / 2).
    Replacing it by omega^2 beyond |tau| = L moves ln det by
    int_{|tau|>L} (u - omega^2) / (2 omega) d tau = -6 e^{-omega L} to first
    order, so ln Delta moves by 3 e^{-omega L}. The window search may move
    ln Delta by half of LN_KAPPA_TARGET, and this truncation takes the other
    half: 3 e^{-omega L} = LN_KAPPA_TARGET / 2.
    """
    return math.log(6.0 / LN_KAPPA_TARGET)


def spectral_phi2(info):
    """Periodic Hill determinant det'(L_kink)/det(L_well).

    On an interval several kink widths long the curvature has returned to the
    well value at both ends, so the periodic Hill matrix is the fluctuation
    operator. The zero mode is the eigenvalue that is removed. The sample
    count starts at NQ_START and doubles until the window search finds a
    window.
    """
    t0 = time.perf_counter()
    L = half_length(info) / info["omega"]
    beta = 2.0 * L
    nq = NQ_START
    while True:
        tau = -L + beta * np.arange(nq) / nq
        curv = u_of(tau, info).reshape(nq, 1, 1)
        try:
            hk = hill_log_ratio(curv, beta, 1)
            break
        except SamplesTooCoarse:
            nq *= 2
    modes = hk["modes"]
    hw = hill_log_ratio(np.full_like(curv, info["omega2"]), beta, 0, modes=modes)
    logdet_k = hk["logdet_inst"] + hk["tail"]
    logdet_w = hw["logdet_inst"] + hw["tail"]
    phi2 = math.exp(logdet_k - logdet_w)
    return {
        "phi2": float(phi2),
        "phi": float(math.sqrt(phi2)),
        "lambda_min": float(hk["dropped_abs"][0]) if hk["dropped_abs"] else None,
        "nq": int(nq),
        "hill_modes": int(modes),
        "half_length_omega": float(half_length(info)),
        "seconds": float(time.perf_counter() - t0),
    }


def rel(a, b):
    return float((a - b) / b)


def main():
    host = begin()
    rows = []
    for pub in PUBLISHED:
        info = well(pub["V0"])
        phi2_exact = 1.0 / (12.0 * info["omega2"])
        chosen = spectral_phi2(info)
        delta = splitting(chosen["phi"], info["action"])
        delta_formula = splitting(math.sqrt(phi2_exact), info["action"])
        spec_times = [spectral_phi2(info)["seconds"] for _ in range(RUNS)]
        row = {
            "V0": pub["V0"],
            "doi": "10.1063/1.3530589",
            "review_doi": "10.1080/0144235X.2018.1472353",
            "published_instanton": pub["instanton"],
            "action": info["action"],
            "omega": info["omega"],
            "phi2_closed_form": phi2_exact,
            "spectral": chosen,
            "relative_phi2_vs_closed_form": rel(chosen["phi2"], phi2_exact),
            "splitting_spectral": delta,
            "splitting_closed_form": delta_formula,
            "relative_spectral_vs_published": rel(delta, pub["instanton"]),
            "relative_spectral_vs_closed_form": rel(delta, delta_formula),
            "spectral_time": bootstrap_median(spec_times),
        }
        rows.append(row)
        print(
            f"V0 {pub['V0']} spectral {delta:.6e} published {pub['instanton']:.6e} "
            f"rel {row['relative_spectral_vs_published']:.3e} closed {row['relative_spectral_vs_closed_form']:+.3e} "
            f"nq {chosen['nq']} modes {chosen['hill_modes']} t {row['spectral_time']['median']:.4f}",
            flush=True,
        )
    payload = {
        "paper": "Richardson and Althorpe, J. Chem. Phys. 134, 054109 (2011)",
        "doi": "10.1063/1.3530589",
        "review": "Richardson, Int. Rev. Phys. Chem. 37, 171 (2018), Table IV",
        "review_doi": "10.1080/0144235X.2018.1472353",
        "potential": "V=V0 (x^2/x0^2 - 1)^2, x0=5 sqrt(V0), hbar=m=1",
        "splitting_formula": "Delta = 2 * Phi^{-1} * sqrt(S/(2 pi)) * exp(-S), Phi^2 = det'(L)/det(L_well)",
        "command": "python3 scripts/si/src/run_doublewell.py",
        "host": finish(host),
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
