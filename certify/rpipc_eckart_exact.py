"""Exact Eckart thermal rates for the RPI+PC scoreboard.

Units are hbar = m = 1.  The symmetric barrier is V0 sech^2(x/a) with
opacity gamma = pi sqrt(2 a^2 V0) = 12; ln kappa is ln(k Z_r) + beta V0 +
ln(2 pi beta), the normalization of `quantum_rate::exact_eckart_rate`.
The asymmetric barrier is V0 sech^2(x/a) + Vinf / (1 + exp(-2x/a)) with
Vinf = -18/pi, V0 = 13.5/pi, a = 8/sqrt(3 pi), the parameters of Dusek,
Lawrence and Richardson, J. Chem. Phys. (2026), doi:10.1063/5.0300435,
Sec. IV B; there the rate k itself is printed.

Each thermal integral is evaluated twice at 50 digits, by tanh-sinh and by
Gauss-Legendre on the same breakpoints.  The reported quadrature gap is the
difference of the two.  The analytic transmission is checked against a
direct numerical solution of the Schrodinger equation at several energies.

These checks are gates: a non-finite or non-positive integral, a quadrature
gap above TOLERANCE, a failed ODE solve or a transmission gap above
TOLERANCE stops the script with a non-zero exit status.
"""

import sys

import numpy as np
from mpmath import mp
from scipy.integrate import solve_ivp

mp.dps = 50
GAMMA = mp.mpf(12)
TOLERANCE = 1e-10
RATIOS = ("0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "1.0", "1.1", "1.2")


def eckart_transmission(energy, a, v0, vinf):
    """Eckart transmission for V0 sech^2(x/a) + Vinf/(1+exp(-2x/a))."""
    if energy <= 0 or energy <= vinf:
        return mp.mpf(0)
    c = 2 / a
    alpha = mp.sqrt(2 * energy) / c
    beta = mp.sqrt(2 * (energy - vinf)) / c
    delta = mp.sqrt(2 * 4 * v0 / c**2 - mp.mpf(1) / 4)
    total = 2 * mp.pi * (alpha + beta)
    difference = 2 * mp.pi * (alpha - beta)
    return (mp.cosh(total) - mp.cosh(difference)) / (mp.cosh(total) + mp.cosh(2 * mp.pi * delta))


def gate(condition, message):
    if not condition:
        sys.exit(f"rpipc_eckart_exact: {message}")


def thermal_integral(beta, transmission, breaks, method):
    integrand = lambda energy: transmission(energy) * mp.exp(-beta * energy)
    value = mp.quad(integrand, breaks, method=method, maxdegree=12)
    gate(mp.isfinite(value) and value > 0, f"{method} thermal integral {value} is not finite and positive")
    return value


def symmetric_row(ratio):
    v0 = mp.mpf(1)
    a = GAMMA / (mp.pi * mp.sqrt(2 * v0))
    b = 1 / mp.mpf(ratio)
    beta = b * GAMMA / v0
    trans = lambda energy: eckart_transmission(energy, a, v0, 0)
    stationary = v0 / b**2 if b > 1 else v0
    breaks = [0, stationary / 4, stationary, (stationary + v0) / 2, v0, v0 + 10 / beta,
              v0 + 40 / beta, v0 + 200 / beta, mp.inf]
    breaks = sorted(set(breaks), key=lambda value: value)
    ts = thermal_integral(beta, trans, breaks, "tanh-sinh")
    gl = thermal_integral(beta, trans, breaks, "gauss-legendre")
    shift = beta * v0 + mp.log(beta)
    exact = mp.log(ts) + shift
    gap = abs(mp.log(gl) - mp.log(ts))
    gate(gap <= TOLERANCE, f"T/Tc {ratio}: quadrature gap {mp.nstr(gap, 3)} exceeds {TOLERANCE}")
    row = {"ratio": ratio, "b": b, "exact": exact, "gap": gap}
    if b > 1:
        lead = mp.log(2 * mp.sqrt(mp.pi * GAMMA / b)) + GAMMA * (b - 1) ** 2 / b
        correction = mp.pi**2 / (4 * GAMMA)
        row["lead"] = lead
        row["linear"] = lead + mp.log1p(correction)
        row["cumulant"] = lead + correction
    return row


def asymmetric_rate():
    v0 = mp.mpf("13.5") / mp.pi
    vinf = mp.mpf(-18) / mp.pi
    a = 8 / mp.sqrt(3 * mp.pi)
    beta = 4 * mp.pi
    trans = lambda energy: eckart_transmission(energy, a, v0, vinf)
    breaks = [0, v0 / 16, v0 / 4, v0 / 2, v0, 2 * v0, 8 * v0, mp.inf]
    ts = thermal_integral(beta, trans, breaks, "tanh-sinh")
    gl = thermal_integral(beta, trans, breaks, "gauss-legendre")
    zr = mp.sqrt(1 / (2 * mp.pi * beta))
    rate = ts / (2 * mp.pi * zr)
    gap = abs(gl / ts - 1)
    gate(gap <= TOLERANCE, f"asymmetric quadrature gap {mp.nstr(gap, 3)} exceeds {TOLERANCE}")
    return rate, gap


def tise_transmission(energy, a, v0, vinf, half_width):
    """Transmission from a direct integration of -psi''/2 + V psi = E psi."""

    def potential(x):
        return v0 / np.cosh(x / a) ** 2 + vinf / (1 + np.exp(-2 * x / a))

    k_left = np.sqrt(2 * energy)
    k_right = np.sqrt(2 * (energy - vinf))
    right = half_width
    psi = np.exp(1j * k_right * right)
    dpsi = 1j * k_right * psi

    def rhs(x, y):
        return [y[1], 2 * (potential(x) - energy) * y[0]]

    sol = solve_ivp(rhs, [right, -half_width], [psi, dpsi], method="DOP853",
                    rtol=1e-13, atol=1e-15)
    gate(sol.success, f"Schrodinger integration at E = {energy} failed: {sol.message}")
    left = sol.t[-1]
    psi_l, dpsi_l = sol.y[0, -1], sol.y[1, -1]
    incoming = 0.5 * (psi_l + dpsi_l / (1j * k_left)) * np.exp(-1j * k_left * left)
    return (k_right / k_left) / abs(incoming) ** 2


def main():
    out = sys.stdout
    out.write("# symmetric Eckart, gamma = 12, hbar = m = 1, 50-digit mpmath\n")
    out.write("# T/Tc\tb\texact_ln_kappa\tquadrature_gap\tanalytic_rpi\tanalytic_rpipc\tanalytic_rpipc_cumulant\n")
    for ratio in RATIOS:
        row = symmetric_row(ratio)
        cells = [row["ratio"], mp.nstr(row["b"], 17), mp.nstr(row["exact"], 25), mp.nstr(row["gap"], 3)]
        for key in ("lead", "linear", "cumulant"):
            cells.append(mp.nstr(row[key], 20) if key in row else "refused")
        out.write("\t".join(cells) + "\n")
    rate, gap = asymmetric_rate()
    out.write("# asymmetric Eckart (DLR 2026 Sec. IV B), beta = 2 beta_c = 4 pi\n")
    out.write(f"asymmetric_exact_rate\t{mp.nstr(rate, 20)}\trelative_quadrature_gap\t{mp.nstr(gap, 3)}\n")
    out.write("# analytic transmission versus direct Schrodinger integration\n")
    out.write("# case\tE\tanalytic\tdirect\trelative_gap\n")
    cases = [
        ("symmetric", float(GAMMA / (mp.pi * mp.sqrt(2))), 1.0, 0.0),
        ("asymmetric", float(8 / mp.sqrt(3 * mp.pi)), float(mp.mpf("13.5") / mp.pi),
         float(mp.mpf(-18) / mp.pi)),
    ]
    for name, a, v0, vinf in cases:
        for fraction in (0.5, 0.8, 1.0, 1.2):
            energy = fraction * v0
            analytic = eckart_transmission(mp.mpf(energy), mp.mpf(a), mp.mpf(v0), mp.mpf(vinf))
            direct = tise_transmission(energy, a, v0, vinf, 22.0 * a)
            gap = abs(direct / float(analytic) - 1)
            gate(np.isfinite(direct) and gap <= TOLERANCE,
                 f"{name} transmission at E = {energy}: gap {gap:.2e} exceeds {TOLERANCE}")
            out.write(f"{name}\t{energy:.6f}\t{mp.nstr(analytic, 15)}\t{direct:.15e}\t{gap:.2e}\n")


if __name__ == "__main__":
    main()
