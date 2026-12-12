"""Independent tunnelling-factor references and the one shared threshold.

The threshold is 1e-7 for every code and every system.
A reference is never the tunnelling factor of the run being judged.
H + CH4 uses the bracketed bead limit of data/records/cbe-jet-ring.json,
the ladder with exact jet Hessians that is the reference of the main text
and of Table si-ref.
Eckart uses the closed form.
The double well uses the instanton splitting of the exact kink.
Malonaldehyde uses the bracketed bead limit of data/records/kappa-bound.json,
the reference of the main text.

A calculation meets the bar when its relative error against the reference
midpoint plus the relative half-width of the reference is at most BAR.

The even-power extrapolations of the three finest bead levels are kept as
separate checks (cbe_extrapolation_check, malo_extrapolation_check). They
are not references: on H + CH4 they use the levels of the bead ladder that
is itself compared, and they carry no bracket.
"""
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np

BAR = 1e-7
REPO = Path(__file__).resolve().parents[3]


def even_power_limit(levels):
    """log kappa = a + b/N^2 + c/N^4 on the three finest levels. Return exp(a)."""
    last = list(levels)[-3:]
    n = np.array([float(row["N"]) for row in last], dtype=np.float64)
    y = np.array([float(row["log_kappa"]) for row in last], dtype=np.float64)
    x2 = 1.0 / n ** 2
    design = np.column_stack([np.ones(3), x2, x2 ** 2])
    coeff = np.linalg.solve(design, y)
    return {
        "kappa": float(math.exp(coeff[0])),
        "log_kappa": float(coeff[0]),
        "levels": [
            {"N": int(row["N"]), "kappa": float(row["kappa"]), "log_kappa": float(row["log_kappa"])}
            for row in last
        ],
    }


def meets_bar(rel, half_width):
    """The bar of the main text: relative error plus reference half-width."""
    return rel is not None and abs(rel) + half_width <= BAR


def cbe_reference():
    """Bracketed bead limit on H + CH4 with jet Hessians, records/cbe-jet-ring.json."""
    doc = json.loads((REPO / "records" / "data" / "records" / "cbe-jet-ring.json").read_text())
    out = {}
    for temperature in ("300", "150"):
        ref = doc["reference"][temperature]
        mid = float(ref["kappa_mid"])
        lo, hi = float(ref["kappa_low"]), float(ref["kappa_high"])
        out[temperature] = {
            "kappa": mid,
            "log_kappa": math.log(mid),
            "kappa_low": lo,
            "kappa_high": hi,
            "half_width": 0.5 * (hi - lo) / mid,
            "source": "data/records/cbe-jet-ring.json reference",
        }
    return out


def cbe_extrapolation_check():
    """Even-power limit of the three finest ffmi levels on H + CH4.

    A separate check of cbe_reference, not a reference: the levels are those
    of the bead ladder that the comparison also scores.
    """
    doc = json.loads((REPO / "records" / "data" / "h2h-analytic.json").read_text())
    out = {}
    for temperature in ("300", "150"):
        levels = doc["cases"][temperature]["methods"]["ffmi"]["levels"]
        fit = even_power_limit(levels)
        fit["source"] = "data/h2h-analytic.json ffmi levels, even powers of 1/N"
        out[temperature] = fit
    return out


def malo_reference():
    """Bracketed bead limit for malonaldehyde at 100 K, records/kappa-bound.json."""
    doc = json.loads((REPO / "records" / "data" / "records" / "kappa-bound.json").read_text())
    lo, hi = (Decimal(v) for v in doc["kappa_inf"])
    mid = (lo + hi) / 2
    return {
        "kappa": float(mid),
        "log_kappa": math.log(float(mid)),
        "kappa_low": float(lo),
        "kappa_high": float(hi),
        "half_width": float((hi - lo) / (hi + lo)),
        "source": "data/records/kappa-bound.json kappa_inf",
    }


def malo_extrapolation_check():
    """Even-power limit of the GFN2 ladder at 100 K. A check, not the reference."""
    doc = json.loads((REPO / "records" / "data" / "records" / "ladder.json").read_text())
    levels = [row for row in doc["rows"] if "kappa" in row and "log_kappa" in row][:14]
    fit = even_power_limit(levels)
    fit["source"] = "data/records/ladder.json, even powers of 1/N"
    return fit


def eckart_reference(ratio):
    import run_eckart as eck

    exact = eck.analytic_kappa(eck.ALPHA_H, int(ratio))
    exact["source"] = "closed form, Karandashev et al., Struct. Dyn. 4, 061501 (2017)"
    return exact


def doublewell_reference(v0):
    import run_doublewell as dw

    info = dw.well(float(v0))
    phi_exact = (1.0 / (12.0 * info["omega2"])) ** 0.5
    kappa = dw.splitting(phi_exact, info["action"])
    return {
        "kappa": float(kappa),
        "source": "exact kink ratio, Richardson, Int. Rev. Phys. Chem. 37, 171 (2018)",
        "action": info["action"],
    }
