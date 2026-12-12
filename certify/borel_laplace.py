"""Borel-Laplace resummation kit: fluctuation referees and the Eckart rate.

Part A, `stieltjes`: the double-well and Eckart top series.  Their Borel
transforms are Stieltjes functions (see `StieltjesWitness` in
`crates/spectral-instanton/src/resurgence.rs`), so the Borel-Pade-Laplace
value is bracketed by consecutive orders.  The kit prints the first-N
Borel-Pade-Laplace error against the direct Pade error and checks that the
Borel S-fraction coefficients are positive.

Part B, `eckart`: the hbar expansion of ln kappa about the thermal instanton
of the exact Eckart rate, the expansion behind the "cumulant" column of
`beyond_rpi_scoreboard.py`.  Normalization V = 1, hbar = 1, opacity
gamma = 12, the large parameter is 1/gamma at fixed b = beta/beta_c.  The
coefficients are computed to any order: the Laplace expansion about the
energy saddle gives the series of the instanton integral, and the exact
Langer shift contributes the convergent series of 2 gamma - 2 pi delta.
Every resummation at order N uses only the first N coefficients of that
series.

    python3 certify/borel_laplace.py stieltjes
    python3 certify/borel_laplace.py eckart
"""

import math
import sys
from fractions import Fraction

from mpmath import mp

mp.dps = 100
GAMMA = mp.mpf(12)
BAR = mp.mpf("1e-4")
ROWS = (mp.mpf(4) / 3, mp.mpf(2), mp.mpf(3), mp.mpf(6), mp.mpf(15))
ORDERS = (1, 2, 3, 4, 5, 6, 8)
PADE_ORDER = 30


def double_factorial(m):
    out = 1
    for k in range(m - 1, 0, -2):
        out *= k
    return out


def eckart_series(c, count):
    return [Fraction((-1) ** n * double_factorial(2 * n), (2 * c) ** n) for n in range(count)]


def quartic_series(z, count):
    return [
        Fraction((-1) ** n * double_factorial(4 * n), math.factorial(n)) * z**n
        for n in range(count)
    ]


def eckart_sum(c):
    return mp.sqrt(mp.pi * c) * mp.exp(c) * mp.erfc(mp.sqrt(c))


def quartic_sum():
    lam, u = mp.mpf(8) / 50, mp.mpf(8) / 2500
    z = lam**2 / (8 * u)
    return (
        mp.sqrt(lam / (2 * u))
        * mp.exp(z)
        * mp.besselk(mp.mpf(1) / 4, z)
        / mp.sqrt(2 * mp.pi / lam)
    )


def s_fraction(c):
    """a_1..a_N of c_0 / (1 + a_1 / (1 + ...)), exact rationals."""
    g = [value / c[0] for value in c]
    out = []
    while len(g) > 1:
        r = [Fraction(1)]
        for n in range(1, len(g)):
            r.append(-sum(g[j] * r[n - j] for j in range(1, n + 1)))
        out.append(r[1])
        g = [Fraction(1)] + [value / r[1] for value in r[2:]]
    return out


def to_mp(value):
    return mp.mpf(value.numerator) / value.denominator


def laplace_of_pade(coefficients, order, epsilon, angle=0):
    """Laplace integral of the diagonal Pade of the Borel series."""
    borel = [
        mp.mpf(value) / mp.factorial(n) if not isinstance(value, Fraction) else to_mp(value) / mp.factorial(n)
        for n, value in enumerate(coefficients[: order + 1])
    ]
    low = order // 2
    p, q = mp.pade(borel, low, order - low)
    phase = mp.expj(angle)

    def integrand(t):
        x = t * phase * epsilon
        return phase * mp.exp(-t * phase) * mp.polyval(p[::-1], x) / mp.polyval(q[::-1], x)

    value = mp.quad(integrand, [0, 1, 5, 20, 60])
    return mp.re(value) if angle == 0 else value


def direct_pade(coefficients, order):
    values = [to_mp(v) if isinstance(v, Fraction) else mp.mpf(v) for v in coefficients[: order + 1]]
    low = order // 2
    p, q = mp.pade(values, low, order - low)
    return mp.polyval(p[::-1], 1) / mp.polyval(q[::-1], 1)


def stieltjes():
    cases = [
        ("Eckart c=2", lambda n: eckart_series(2, n), eckart_sum(2)),
        ("Eckart c=12", lambda n: eckart_series(12, n), eckart_sum(12)),
        ("double-well top", lambda n: quartic_series(Fraction(1, 32), n), quartic_sum()),
    ]
    print("| series | terms | Borel S-fraction a_k all > 0 | direct Pade error | Borel-Pade-Laplace error |")
    print("|---|---:|:---:|---:|---:|")
    for label, build, exact in cases:
        for count in (6, 8, 10, 12, 16, 24):
            series = build(count)
            borel = [value / math.factorial(n) for n, value in enumerate(series)]
            positive = all(a > 0 for a in s_fraction(borel))
            order = count - 1
            direct = direct_pade(series, order) - exact
            resummed = laplace_of_pade(series, order, 1) - exact
            print(
                f"| {label} | {count} | {positive} | {mp.nstr(direct, 3)} "
                f"| {mp.nstr(resummed, 3)} |"
            )


def model(asymptote):
    shape = 2 - asymptote + 2 * mp.sqrt(1 - asymptote)
    length = GAMMA / (mp.pi * mp.sqrt(shape))
    delta = mp.sqrt((GAMMA / mp.pi) ** 2 - mp.mpf(1) / 4)
    beta_c = mp.pi * length * (1 + 1 / mp.sqrt(1 - asymptote))
    return length, delta, beta_c


def transmission(asymptote, energy):
    length, delta, _ = model(asymptote)
    if energy <= asymptote:
        return mp.mpf(0)
    left = length * mp.sqrt(energy)
    right = length * mp.sqrt(energy - asymptote)
    total = 2 * mp.pi * (left + right)
    difference = 2 * mp.pi * (left - right)
    langer = 2 * mp.pi * delta
    return (mp.cosh(total) - mp.cosh(difference)) / (mp.cosh(total) + mp.cosh(langer))


def saddle(asymptote, b):
    """Energy saddle of beta (1 - E) + 2 pi L (sqrt E + sqrt(E - A))."""
    length, _, beta_c = model(asymptote)
    beta = b * beta_c
    c = 2 * mp.pi * length
    if asymptote == 0:
        return (c / beta) ** 2, beta, c
    low, high = asymptote + mp.mpf(10) ** -60, mp.mpf(1)
    for _ in range(500):
        middle = (low + high) / 2
        slope = -beta + c * (1 / (2 * mp.sqrt(middle)) + 1 / (2 * mp.sqrt(middle - asymptote)))
        low, high = (middle, high) if slope > 0 else (low, middle)
    return (low + high) / 2, beta, c


def exact_log_rate(asymptote, b):
    length, _, beta_c = model(asymptote)
    beta = b * beta_c
    value = mp.quad(
        lambda energy: beta * mp.exp(beta * (1 - energy)) * transmission(asymptote, energy),
        [asymptote, (asymptote + 1) / 2, 1, 2, mp.inf],
    )
    return mp.log(value)


def laplace_coefficients(asymptote, b, orders):
    """s_0..s_orders: the instanton integral over its Gaussian, in powers of 1/gamma.

    With x = E - E*, the exponent is -q x^2 / 2 + sum_{k>=3} g_k x^k and
    g_k, q are proportional to gamma at fixed b.  Each term of the formal
    series in h = gamma^(-1/2) is a Gaussian moment.
    """
    energy, beta, c = saddle(asymptote, b)
    g = {}
    for k in range(2, 2 * orders + 3):
        binom = mp.binomial(mp.mpf(1) / 2, k)
        g[k] = c * binom * (energy ** (mp.mpf(1) / 2 - k) + (energy - asymptote) ** (mp.mpf(1) / 2 - k))
    q = -2 * g[2]
    scaled = {
        k: g[k] * q ** (-mp.mpf(k) / 2) / GAMMA ** (1 - mp.mpf(k) / 2)
        for k in range(3, 2 * orders + 3)
    }
    rows = [{0: mp.mpf(1)}]
    for n in range(1, 2 * orders + 1):
        acc = {}
        for j in range(1, n + 1):
            weight = j * scaled[j + 2]
            for power, value in rows[n - j].items():
                acc[power + j + 2] = acc.get(power + j + 2, 0) + weight * value
        rows.append({power: value / n for power, value in acc.items()})
    series = []
    for n in range(orders + 1):
        series.append(sum(value * double_factorial(power) for power, value in rows[2 * n].items()))
    return series, (energy, beta, c, q)


def log_series(s, count):
    out = [mp.mpf(0)] * (count + 1)
    for n in range(1, count + 1):
        out[n] = s[n] - sum(mp.mpf(k) / n * out[k] * s[n - k] for k in range(1, n))
    return out


def langer_series(count):
    """2 gamma - 2 pi delta = sum_n l_n gamma^-n, odd n only."""
    x = lambda e: mp.pi**2 * e**2 / 4
    series = [mp.mpf(0)] * (count + 1)
    for m in range(1, count + 1):
        order = 2 * m - 1
        if order > count:
            break
        series[order] = (
            2
            * mp.binomial(mp.mpf(1) / 2, m)
            * (-1) ** (m + 1)
            * (mp.pi**2 / 4) ** m
        )
    return series


def eckart_row(asymptote, b):
    exact = exact_log_rate(asymptote, b)
    s, (energy, beta, c, q) = laplace_coefficients(asymptote, b, max(ORDERS) + 2)
    epsilon = 1 / GAMMA
    leading = (
        mp.log(beta)
        + beta * (1 - energy)
        - 2 * GAMMA
        + c * (mp.sqrt(energy) + mp.sqrt(energy - asymptote))
        + mp.log(mp.sqrt(2 * mp.pi / q))
    )
    ell = log_series(s, max(ORDERS) + 2)
    lang = langer_series(max(ORDERS) + 2)
    cumulant = [ell[n] + lang[n] for n in range(len(ell))]
    gap = lambda value: (leading + value - exact) / BAR
    out = {"exact": exact, "leading_gap": (leading - exact) / BAR}
    for order in ORDERS:
        partial = sum(cumulant[n] * epsilon**n for n in range(1, order + 1))
        padded = None
        if order >= 2:
            padded = laplace_of_pade(cumulant, order, epsilon)
        out[order] = (gap(partial), None if padded is None else gap(padded))
    deep = laplace_of_pade(cumulant, PADE_ORDER if len(cumulant) > PADE_ORDER else len(cumulant) - 1, epsilon)
    out["resummed_gap"] = gap(deep)
    return out, cumulant, s


def eckart():
    for title, asymptote in (
        ("Symmetric Eckart, gamma=12", mp.mpf(0)),
        ("Asymmetric Eckart, A=0.25, gamma=12", mp.mpf("0.25")),
    ):
        print(f"## {title}")
        print()
        print("Gap = (approximation - exact) / 1e-4 in ln kappa; the bar is 1.")
        print()
        header = "| b | leading | " + " | ".join(
            f"N={n} sum / Borel" for n in ORDERS
        ) + " |"
        print(header)
        print("|---:|---:|" + "---:|" * len(ORDERS))
        for b in ROWS:
            row, _, _ = eckart_row(asymptote, b)
            cells = []
            for order in ORDERS:
                total, borel = row[order]
                cells.append(
                    f"{mp.nstr(total, 4)} / " + ("-" if borel is None else mp.nstr(borel, 4))
                )
            print(f"| {mp.nstr(b, 4)} | {mp.nstr(row['leading_gap'], 5)} | " + " | ".join(cells) + " |")
        print()


def leading_log(asymptote, b):
    energy, beta, c = saddle(asymptote, b)
    q = -2 * c * mp.binomial(mp.mpf(1) / 2, 2) * (
        energy ** (mp.mpf(-3) / 2) + (energy - asymptote) ** (mp.mpf(-3) / 2)
    )
    return (
        mp.log(beta)
        + beta * (1 - energy)
        - 2 * GAMMA
        + c * (mp.sqrt(energy) + mp.sqrt(energy - asymptote))
        + mp.log(mp.sqrt(2 * mp.pi / q))
    )


def stability():
    asymptote = mp.mpf("0.25")
    print("Contour dependence of the Laplace integral (asymmetric, N=30).")
    print("Gap = (leading + correction - exact) / 1e-4; the differences are in the")
    print("same units. They test the rotated contours only at this order and")
    print("precision; they do not prove the analytic structure of the Borel transform.")
    print()
    print("| b | N=30 gap at 0 deg | gap(+20 deg) - gap(0) | gap(-20 deg) - gap(0) |")
    print("|---:|---:|---:|---:|")
    for b in (mp.mpf(3), mp.mpf(6), mp.mpf(15)):
        exact = exact_log_rate(asymptote, b)
        leading = leading_log(asymptote, b)
        s, _ = laplace_coefficients(asymptote, b, 32)
        ell = log_series(s, 32)
        lang = langer_series(32)
        cumulant = [ell[n] + lang[n] for n in range(33)]
        epsilon = 1 / GAMMA
        base = laplace_of_pade(cumulant, 30, epsilon, 0)
        up = laplace_of_pade(cumulant, 30, epsilon, mp.pi / 9)
        down = laplace_of_pade(cumulant, 30, epsilon, -mp.pi / 9)
        gap = (leading + base - exact) / BAR
        print(
            f"| {mp.nstr(b, 3)} | {mp.nstr(gap, 12)} "
            f"| {mp.nstr(mp.re(up - base) / BAR, 3)} + {mp.nstr(mp.im(up - base) / BAR, 3)}j "
            f"| {mp.nstr(mp.re(down - base) / BAR, 3)} + {mp.nstr(mp.im(down - base) / BAR, 3)}j |"
        )
    print()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("stieltjes", "all"):
        stieltjes()
        print()
    if mode in ("eckart", "all"):
        eckart()
        stability()
