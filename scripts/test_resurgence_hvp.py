"""Exact and certified checks behind the fluctuation series and its S-fraction.

- The Gaussian-moment series reproduces the three closed rationals of the
  six-jet, the Eckart series from its exact derivatives at the top, and the
  pure-quartic recurrence.
- Sollya bounds the Eckart references; mpmath evaluates them in closed form
  and by quadrature, and the quartic one by the Bessel form and by quadrature.
- On the exact Eckart series `(-1)^n (2n-1)!! / (2c)^n` and on the quartic
  top, every S-fraction coefficient is positive, every convergent with an
  even number of coefficients is above the sum and every odd one below it.
"""

import math
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import mpmath as mp

mp.mp.dps = 40
ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton"
TERMS = 10


def fail(name, detail):
    raise SystemExit(f"FAIL {name}: {detail}")


def double_factorial(m):
    out = 1
    for k in range(m - 1, 0, -2):
        out *= k
    return out


def gammas(lam, derivatives, top):
    """Gamma_0..Gamma_top at eps = 1 from J_2 = lam and J_k, k >= 3."""
    a = {j: Fraction(derivatives.get(j + 2, 0)) / math.factorial(j + 2) for j in range(1, 2 * top + 1)}
    rows = [{0: Fraction(1)}]
    for n in range(1, 2 * top + 1):
        acc = {}
        for j in range(1, n + 1):
            for m, value in rows[n - j].items():
                acc[m + j + 2] = acc.get(m + j + 2, 0) - j * a[j] * value
        rows.append({m: value / n for m, value in acc.items()})
    out = []
    for order in range(top + 1):
        total = Fraction(0)
        for m, value in rows[2 * order].items():
            total += value * double_factorial(m) / Fraction(lam) ** (m // 2)
        out.append(total)
    return out


def sech_squared_derivatives(barrier, top):
    """D^k [V0 sech^2 q] at q = 0 from d/dq P(T) = P'(T) (1 - T^2), T = tanh q."""
    polynomial = [Fraction(1), Fraction(0), Fraction(-1)]
    out = {}
    for k in range(top + 1):
        out[k] = barrier * polynomial[0]
        derivative = [i * c for i, c in enumerate(polynomial)][1:]
        polynomial = [Fraction(0)] * (len(derivative) + 2)
        for i, c in enumerate(derivative):
            polynomial[i] += c
            polynomial[i + 2] -= c
    return out


def rust_pair(text, name):
    match = re.search(rf"const {name}: \(f64, f64\) = \(([^,]+), ([^)]+)\);", text)
    if match is None:
        fail(name, "constant not found")
    return float(match.group(1)), float(match.group(2))


def eckart(c):
    return mp.sqrt(mp.pi * c) * mp.exp(c) * mp.erfc(mp.sqrt(c))


def eckart_series(c, count):
    return [Fraction((-1) ** n * double_factorial(2 * n), (2 * c) ** n) for n in range(count)]


def quartic_series(z, count):
    return [Fraction((-1) ** n * double_factorial(4 * n), math.factorial(n)) * z**n for n in range(count)]


def quartic_top():
    """E exp(-s^4 / 32): the top of the V0 = 2 double well at eps = 1."""
    lam, u = mp.mpf(8) / 50, mp.mpf(8) / 2500
    z = lam**2 / (8 * u)
    bessel = mp.sqrt(lam / (2 * u)) * mp.exp(z) * mp.besselk(mp.mpf(1) / 4, z) / mp.sqrt(2 * mp.pi / lam)
    quadrature = mp.quad(lambda s: mp.exp(-(s**2) / 2 - s**4 / 32), [-mp.inf, 0, mp.inf]) / mp.sqrt(2 * mp.pi)
    return bessel, quadrature


def test_closed_rationals():
    for lam, nu, mu, p5, p6 in [
        (Fraction(3, 2), Fraction(2, 5), Fraction(7, 3), Fraction(-1, 4), Fraction(5, 7)),
        (Fraction(-2, 3), Fraction(1, 9), Fraction(4, 5), Fraction(3, 2), Fraction(-6, 11)),
    ]:
        g = gammas(lam, {3: nu, 4: mu, 5: p5, 6: p6}, 3)
        g1 = (5 * nu**2 - 3 * lam * mu) / (24 * lam**3)
        g2 = (
            -24 * lam**3 * p6 + 105 * lam**2 * mu**2 + 168 * lam**2 * nu * p5
            - 630 * lam * mu * nu**2 + 385 * nu**4
        ) / (1152 * lam**6)
        g3 = 7 * (
            3240 * lam**4 * mu * p6 + 1944 * lam**4 * p5**2 - 7425 * lam**3 * mu**3
            - 35640 * lam**3 * mu * nu * p5 - 11880 * lam**3 * nu**2 * p6
            + 96525 * lam**2 * mu**2 * nu**2 + 51480 * lam**2 * nu**3 * p5
            - 160875 * lam * mu * nu**4 + 60775 * nu**6
        ) / (414720 * lam**9)
        if g[1:] != [g1, g2, g3]:
            fail("closed rationals", f"{g[1:]} against {[g1, g2, g3]}")
    top = TERMS - 1
    for barrier in (Fraction(2), Fraction(12)):
        derivatives = sech_squared_derivatives(barrier, 2 * top + 2)
        got = gammas(derivatives[2], derivatives, top)
        if got != eckart_series(barrier, TERMS):
            fail("Eckart series", f"{got} against {eckart_series(barrier, TERMS)}")
    lam, j4 = Fraction(-8, 50), Fraction(48, 2500)
    z = j4 / (24 * lam**2)
    if z != Fraction(1, 32) or gammas(lam, {4: j4}, top) != quartic_series(z, TERMS):
        fail("quartic recurrence", f"z = {z}")
    print("PASS closed rationals")


def test_references():
    tests = (CRATE / "tests" / "resurgence_hvp.rs").read_text()
    sollya = shutil.which("sollya")
    if sollya is None:
        fail("Sollya", "sollya is not on PATH")
    out = subprocess.run(
        [sollya, str(ROOT / "certify" / "resurgence_hvp.sollya")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    bounds = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            bounds[int(parts[0])] = (float(parts[1]), float(parts[2]))
    for c, name in [(2, "ECKART_2"), (12, "ECKART_12")]:
        if bounds.get(c) != rust_pair(tests, name):
            fail(name, f"Sollya {bounds.get(c)} against {rust_pair(tests, name)}")
        lower, upper = bounds[c]
        value = eckart(c)
        quadrature = mp.quad(lambda w: mp.exp(-c * w * w) / (1 + w * w), [-mp.inf, mp.inf]) * mp.sqrt(c / mp.pi)
        if not (lower <= value <= upper and abs(value - quadrature) < mp.mpf(10) ** -30):
            fail(name, f"mpmath {value} quadrature {quadrature}")
    bessel, quadrature = quartic_top()
    lower, upper = rust_pair(tests, "QUARTIC_TOP")
    if abs(bessel - quadrature) >= mp.mpf(10) ** -30 or not (lower <= bessel <= upper):
        fail("QUARTIC_TOP", f"Bessel {bessel} quadrature {quadrature} against [{lower}, {upper}]")
    if math.nextafter(lower, 2.0) != upper:
        fail("QUARTIC_TOP", "the bounds are not adjacent doubles")
    print("PASS references")


def s_fraction(c):
    """a_1..a_N of c_0 / (1 + a_1 / (1 + ...)), in exact rationals."""
    g = [value / c[0] for value in c]
    out = []
    while len(g) > 1:
        r = [Fraction(1)]
        for n in range(1, len(g)):
            r.append(-sum(g[j] * r[n - j] for j in range(1, n + 1)))
        out.append(r[1])
        g = [Fraction(1)] + [value / r[1] for value in r[2:]]
    return out


def convergent(head, fraction):
    tail = Fraction(1)
    for a in reversed(fraction):
        tail = 1 + a / tail
    return head / tail


def test_convergent_sides():
    cases = [(eckart_series(c, TERMS), eckart(c), f"Eckart c = {c}") for c in (1, 2, 5, 12)]
    cases.append((quartic_series(Fraction(1, 32), TERMS), quartic_top()[0], "quartic top"))
    for series, exact, label in cases:
        fraction = s_fraction(series)
        if any(a <= 0 for a in fraction):
            fail("S-fraction", f"a non-positive coefficient {fraction} ({label})")
        for k in range(len(fraction) + 1):
            value = convergent(series[0], fraction[:k])
            value = mp.mpf(value.numerator) / value.denominator
            if (value < exact) if k % 2 == 0 else (value > exact):
                fail("S-fraction", f"convergent {k} = {value} on the wrong side of {exact} ({label})")
    print("PASS convergent sides")


if __name__ == "__main__":
    test_closed_rationals()
    test_references()
    test_convergent_sides()
