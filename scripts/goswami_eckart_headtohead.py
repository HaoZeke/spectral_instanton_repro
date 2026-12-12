#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mpmath>=1.3",
# ]
# ///
"""Closed-form comparison of crossover rate theories on the symmetric Eckart barrier.

Units: hbar = m = 1, barrier height 1, V(x) = sech^2(x/a). The opacity is
alpha = 2 pi V0 / omega_b, the crossover is beta_c = alpha, and rho = beta/beta_c.
Every column is an independent mpmath evaluation; none calls the Rust solver.

Columns (relative error in kappa against the exact thermal transmission):

- kemble: uniform flux integral with N(E) = 1/(1 + exp W0(E)).
- uniform_lo: leading-order uniform connection of J. Chem. Phys. 161, 184115
  (2024), Eq. (51), with the one-dimensional Eckart action in closed form.
- instanton: steepest-descent value of the Kemble integral, defined for rho > 1.
- instanton_pc_linear / instanton_pc_cumulant: the instanton times (1 + Gamma_1)
  or exp(Gamma_1), with Gamma_1 = pi^2/(4 alpha) its first correction in hbar.
- sctst2: semiclassical transition state theory from second-order vibrational
  perturbation theory at the saddle, constant term included. On this barrier
  x_FF = -1/(2 a^2) and G0 = -1/(8 a^2), which give the barrier-penetration
  integral theta(E) = (d/2)(1 - sqrt(E/V0')) with V0' = 1 + G0 and
  d = sqrt(4 alpha^2 - pi^2), and N(E) = 1/(1 + exp 2 theta).
- w0w2: uniform flux integral with N(E) = 1/(1 + exp[W0(E) + W2]),
  W2 = -pi^2/(4 alpha), the second-order period that the thermal factor uses.

Writes data/records/goswami-eckart-headtohead.json.
"""

from __future__ import annotations

import json
import pathlib
import re

import mpmath as mp

mp.mp.dps = 50
REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "records" / "goswami-eckart-headtohead.json"
ALPHAS = (6, 12)
RHOS = ("0.6", "0.8", "0.9", "1.0", "1.1", "1.2", "4/3", "1.5", "2.0", "3.0", "6.0")
PANELS = [0, 0.05, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8, 30]


def uniform_lo(alpha, z):
    beta = z * alpha

    def term(n):
        n = mp.mpf(n)
        gap = beta - n * alpha
        phi = abs(gap) / mp.sqrt(beta)
        pre = 2 * alpha * n * mp.sqrt(mp.pi / beta)
        edge = 1 / (2 * mp.sqrt(mp.pi) * phi)
        if gap > 0:
            body = edge + mp.exp(phi**2) * mp.erfc(-phi) / 2
        else:
            body = -edge + mp.exp(phi**2) * mp.erfc(phi) / 2
        return (-1) ** (int(n) + 1) * pre * body

    return mp.pi * z / mp.sin(mp.pi * z) + mp.nsum(term, [1, mp.inf], method="alternating")


def row(alpha, rho_label):
    alpha = mp.mpf(alpha)
    z = mp.mpf(eval(rho_label, {"__builtins__": {}}))  # "4/3" or a decimal literal
    beta = z * alpha
    d = mp.sqrt(4 * alpha**2 - mp.pi**2)

    def ln_exact(e):
        s = mp.sinh(alpha * mp.sqrt(e)) ** 2
        return mp.log(s) - mp.log(s + mp.cosh(d / 2) ** 2)

    exact = beta * mp.quad(lambda e: mp.exp(-beta * (e - 1) + ln_exact(e)) if e > 0 else 0, PANELS)

    def flux(w2):
        return beta * mp.quad(
            lambda e: mp.exp(-beta * (e - 1) - mp.log1p(mp.exp(2 * alpha * (1 - mp.sqrt(e)) + w2))), PANELS
        )

    v_shift = 1 - mp.pi**2 / (4 * alpha**2)  # V0 + G0 in units of V0

    def sctst_exponent(e):
        return d * (1 - mp.sqrt(e / v_shift))

    sctst = beta * mp.quad(lambda e: mp.exp(-beta * (e - 1) - mp.log1p(mp.exp(sctst_exponent(e)))), PANELS)

    # The pole of the parabolic term at integer rho is removable; the symmetric
    # average about the integer is the finite value to second order in the offset.
    if abs(z - mp.nint(z)) < mp.mpf("1e-12"):
        h = mp.mpf("1e-8")
        uni = (uniform_lo(alpha, z + h) + uniform_lo(alpha, z - h)) / 2
    else:
        uni = uniform_lo(alpha, z)
    gamma1 = mp.pi**2 / (4 * alpha)
    inst = 2 * alpha * mp.sqrt(mp.pi / beta) * mp.exp((beta - alpha) ** 2 / beta) if z > 1 else None

    def err(value):
        return None if value is None else float(value / exact - 1)

    return {
        "alpha": int(alpha),
        "rho": float(z),
        "ln_kappa_exact": float(mp.log(exact)),
        "rel_err": {
            "kemble": err(flux(0)),
            "uniform_lo": err(uni),
            "instanton": err(inst),
            "instanton_pc_linear": err(None if inst is None else inst * (1 + gamma1)),
            "instanton_pc_cumulant": err(None if inst is None else inst * mp.exp(gamma1)),
            "sctst2": err(sctst),
            "w0w2": err(flux(-gamma1)),
        },
    }


# Non-Eckart barriers of the benchmark: V = 1 - c2 x^2 + c4 x^4 + ... at the top.
SHAPES = {
    "gaussian": (mp.mpf(1), mp.mpf(1) / 2),
    "lorentz2": (mp.mpf(2), mp.mpf(3)),
    "broad-sech": (mp.mpf(1) / 2, mp.mpf(1) / 6),
}
BENCH = REPO / "benchmarks" / "goswami_factor_multisystem.txt"
ROW = re.compile(
    r"(gaussian|lorentz2|broad-sech)\.a(\d+)\.row rho=([\d.]+) exact=([\d.]+).*?"
    r"kemble=([+-][\d.]+)% G=([+-][\d.]+)% G_dyn=([+-][\d.]+)%"
)


def sctst2_non_eckart(name, alpha, rho):
    """Second-order SCTST with its constant term from the saddle-point quartic.

    The mass follows from beta_c = alpha: omega_b = 2 pi / alpha and
    m = 2 c2 / omega_b^2. |x_FF| = f4 / (16 m^2 omega_b^2) and
    G0 = -f4 / (64 m^2 omega_b^2) with f4 = 24 c4. Where the quadratic for
    theta(E) has no real root the transmission is zero.
    """
    c2, c4 = SHAPES[name]
    wb = 2 * mp.pi / alpha
    m = 2 * c2 / wb**2
    f4 = 24 * c4
    x = f4 / (16 * m**2 * wb**2)
    g0 = -f4 / (64 * m**2 * wb**2)
    beta = rho * alpha

    def transmission(e):
        disc = wb**2 - 4 * x * (1 + g0 - e)
        if disc < 0:
            return mp.mpf(0)
        theta = mp.pi * (wb - mp.sqrt(disc)) / (2 * x)
        return mp.exp(-mp.log1p(mp.exp(2 * theta))) if theta < 300 else mp.mpf(0)

    return beta * mp.quad(lambda e: mp.exp(-beta * (e - 1)) * transmission(e), [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 10, 30])


def non_eckart_rows():
    out = []
    for line in BENCH.read_text().splitlines():
        hit = ROW.match(line)
        if not hit:
            continue
        name, alpha, rho, ln_exact = hit[1], int(hit[2]), float(hit[3]), float(hit[4])
        value = sctst2_non_eckart(name, mp.mpf(alpha), mp.mpf(rho))
        out.append(
            {
                "barrier": name,
                "alpha": alpha,
                "rho": rho,
                "ln_kappa_exact_benchmark": ln_exact,
                "rel_err": {
                    "sctst2": float(value / mp.exp(ln_exact) - 1),
                    "kemble_benchmark": float(hit[5]) / 100,
                    "goswami_benchmark": float(hit[6]) / 100,
                    "goswami_dynamic_benchmark": float(hit[7]) / 100,
                },
            }
        )
    return out


# Table I of Pollak and Upadhyayula, J. Chem. Phys. 160, 184110 (2024): thermal
# transmission factors of the symmetric Eckart barrier with V/(hbar omega) =
# 6/pi (alpha = 12 here) at u = hbar beta omega (rho = u / 2 pi). Columns:
# exact, fourth-order theory, modified second order, modified fourth order.
PUBLISHED_FOURTH_ORDER = {
    4: (2.07134, 2.07145, 2.09712, 2.07166),
    6: (5.19867, 5.19940, 5.37216, 5.20151),
    8: (21.7693, 21.7761, 23.3520, 21.8163),
    10: (161.906, 162.009, 183.317, 162.990),
    12: (1973.35, 1975.70, 2379.65, 2003.76),
    16: (740436.0, 743031.0, 1014484.0, 774284.0),
    20: (5.34360e8, 5.38635e8, 8.29380e8, 5.83249e8),
}


def fourth_order_rows():
    """Published fourth-order results beside the W0 + W2 flux integral."""
    alpha = mp.mpf(12)
    d = mp.sqrt(4 * alpha**2 - mp.pi**2)
    out = []
    for u, (exact_pub, svpt4, msvpt2, msvpt4) in PUBLISHED_FOURTH_ORDER.items():
        beta = alpha * u / (2 * mp.pi)
        panels = [0, 0.05, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8, 30]

        def ln_exact(e):
            s = mp.sinh(alpha * mp.sqrt(e)) ** 2
            return mp.log(s) - mp.log(s + mp.cosh(d / 2) ** 2)

        exact = beta * mp.quad(lambda e: mp.exp(-beta * (e - 1) + ln_exact(e)) if e > 0 else 0, panels)
        flux = beta * mp.quad(
            lambda e: mp.exp(
                -beta * (e - 1) - mp.log1p(mp.exp(2 * alpha * (1 - mp.sqrt(e)) - mp.pi**2 / (4 * alpha)))
            ),
            panels,
        )
        out.append(
            {
                "u": u,
                "rho": float(u / (2 * mp.pi)),
                "kappa_exact_published": exact_pub,
                "kappa_exact_here": float(exact),
                "rel_err": {
                    "svpt4": svpt4 / exact_pub - 1,
                    "msvpt2": msvpt2 / exact_pub - 1,
                    "msvpt4": msvpt4 / exact_pub - 1,
                    "w0w2": float(flux / exact - 1),
                },
            }
        )
    return out


DRIVER = REPO / "data" / "records" / "uniform-crossover-driver-v0.4.4.json"


def driver_check():
    """Largest gap in ln kappa between uniform_lo and the released crate driver."""
    worst = mp.mpf(0)
    for item in json.loads(DRIVER.read_text())["rows"]:
        if item["barrier"] != "symmetric":
            continue
        z = 1 / mp.mpf(str(item["t_over_tc"]))
        if abs(z - 1) < mp.mpf("1e-12"):
            h = mp.mpf("1e-8")
            value = (uniform_lo(mp.mpf(12), z + h) + uniform_lo(mp.mpf(12), z - h)) / 2
        else:
            value = uniform_lo(mp.mpf(12), z)
        worst = max(worst, abs(mp.log(value) - mp.mpf(repr(item["uniform_ln_kappa"]))))
    return float(worst)


def main() -> None:
    record = {
        "purpose": "Crossover rate theories on the symmetric Eckart barrier against the exact thermal transmission",
        "units": "hbar = m = 1, barrier height 1; alpha = 2 pi V0 / omega_b; rho = beta / beta_c",
        "method": "closed-form mpmath quadrature and series at 50 digits; see the module docstring for each column",
        "command": "uv run --script scripts/goswami_eckart_headtohead.py",
        "uniform_lo_check": {
            "against": "data/records/uniform-crossover-driver-v0.4.4.json",
            "rows": "symmetric, opacity 12, T/Tc from 0.7 to 1.3",
            "max_abs_diff_ln_kappa": driver_check(),
        },
        "rows": [row(a, r) for a in ALPHAS for r in RHOS],
        "fourth_order_rows": fourth_order_rows(),
        "non_eckart_note": "sctst2 is computed here; the exact value and the other columns are read from benchmarks/goswami_factor_multisystem.txt",
        "non_eckart_rows": non_eckart_rows(),
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(REPO)} ({len(record['rows'])} + {len(record['non_eckart_rows'])} rows)")


if __name__ == "__main__":
    main()
