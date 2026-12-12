"""Interval checks for the action bounds.

Inequalities use outward bounds. An identity check requires overlapping
enclosures and is a consistency check. Lean proves the analytic statements.
"""

import json
from pathlib import Path

from mpmath import iv, mp

mp.dps = 50
iv.dps = mp.dps


def fail(name, detail):
    raise SystemExit(f"FAIL {name}: {detail}")


def check(name, cond, detail=""):
    if not cond:
        fail(name, detail)
    print(f"PASS {name}")


def sinc_gap():
    # Each decimal sample is enclosed by an interval.
    # The Lean theorem `sinc_gap` is the statement for every real u.
    worst = None
    for i in range(1, 2501):
        step = iv.mpf(i) * iv.mpf("0.002")
        gap = 1 - iv.sin(step) ** 2 / step ** 2
        upper = step ** 2 / 3
        if gap.a < 0 or gap.b > upper.a:
            fail("sinc_gap", f"u={step} gap={gap} upper={upper}")
        slack = upper.a - gap.b
        if worst is None or slack.a < worst.a:
            worst = slack
    # Large phase: 1 - sinc^2 <= 1 <= u^2/3.
    for u0 in ("4", "10", "20"):
        step = iv.mpf(u0)
        gap = 1 - (iv.sin(step) / step) ** 2
        if gap.a < 0 or gap.b > (step ** 2 / 3).a:
            fail("sinc_gap_large", f"u={u0}")
    check("sinc_gap", True)
    print(f"Minimum lower margin on 2,500 samples: {worst.a}")


def kink_action():
    a = iv.mpf(5)
    v0 = iv.mpf(2)
    closed = (iv.mpf(4) / 3) * a * iv.sqrt(2 * v0)
    # Antiderivative sqrt(2 V0) * (x - x^3/(3 a^2)) from -a to a.
    root = iv.sqrt(2 * v0)
    ant = lambda z: root * (z - z ** 3 / (3 * a ** 2))
    exact = ant(a) - ant(-a)
    if not (exact.a <= closed.b and closed.a <= exact.b):
        fail("kink_antideriv", f"{exact} vs {closed}")
    # Range enclosure of sqrt(2 V0) * (1 - x^2/a^2) on [-a, a].
    # Each panel contributes (range of the integrand) times (panel width).
    n = 400
    lo = iv.mpf(-5)
    hi = iv.mpf(5)
    width = (hi - lo) / n
    total = iv.mpf(0)
    for i in range(n):
        left = lo + width * i
        right = lo + width * (i + 1)
        span = iv.mpf([left.a, right.b])
        fx = root * (1 - span ** 2 / a ** 2)
        total += fx * (right - left)
    if not (total.a <= closed.a and closed.b <= total.b):
        fail("kink_action", f"enclosure {total} does not contain {closed}")
    check("kink_action", True, f"enclosure {total}")


def eckart_bounds():
    alpha = iv.mpf(12)
    for delta in (iv.mpf("0"), iv.mpf("0.1"), iv.mpf("0.5"), iv.mpf("1")):
        reduced = -alpha * delta ** 2 / (1 + delta)
        if not (reduced.b <= 0 and reduced.a >= (-alpha * delta ** 2).b):
            fail("eckart_near", f"delta={delta} S={reduced}")
    for b in (iv.mpf(1), iv.mpf(2), iv.mpf(8), iv.mpf(20)):
        full = 2 * alpha - alpha / b
        if full.b > (2 * alpha).b or full.a < alpha.a:
            fail("eckart_low", f"b={b} full={full}")
    check("eckart_bounds", True)


def quartic_near():
    omega = iv.mpf(1)
    lam = iv.mpf(1)
    c = 2 * iv.pi * omega ** 3 / lam
    for delta in (iv.mpf("0.01"), iv.mpf("0.2"), iv.mpf("1")):
        num = (2 * delta + delta ** 2) ** 2
        den = (1 + delta) ** 3
        magnitude = c * num / den
        lo = (iv.mpf(9) / 8) * c * delta ** 2
        hi = 4 * c * delta ** 2
        # At delta = 1 the lower inequality is equality. Compare the
        # exact rational factors before multiplication by the common c.
        ratio = (2 + delta) ** 2 / den
        if not (c.a > 0 and ratio.a >= (iv.mpf(9) / 8).b and ratio.b <= 4):
            fail("quartic_ratio", f"delta={delta} ratio={ratio}")
        if magnitude.a < lo.a or magnitude.b > hi.b:
            fail("quartic_near", f"delta={delta} mag={magnitude} lo={lo} hi={hi}")
    check("quartic_near", True)


def hill_algebra():
    for J in (iv.mpf(2), iv.mpf(5), iv.mpf("10.5")):
        for C in (iv.mpf(0), iv.mpf("3.25")):
            left = C / (2 * J) ** 3
            right = (iv.mpf(1) / 7) * (C / J ** 3 - C / (2 * J) ** 3)
            if not (left.a <= right.b and right.a <= left.b):
                fail("tail_double", f"J={J} C={C} {left} vs {right}")
    j = iv.mpf("3.5")
    n = iv.mpf("1.25")
    left = 1 / (j ** 2 * (j + n) ** 2)
    right = (1 / n ** 2) * (1 / j - 1 / (j + n)) ** 2
    if not (left.a <= right.b and right.a <= left.b):
        fail("pair_kernel", f"{left} vs {right}")
    check("hill_algebra", True)


def matsubara_products():
    # sinh: partial product P, tail exp(y^2/(pi^2 N)) from sum_{j>N} 1/j^2 <= 1/N.
    # sin: factors lie in (0, 1), so the partial product sits above sin(y)/y.
    # For z <= 1/2, 1/(1-z) <= exp(2z), and sum_{j>N} z_j <= y^2/(pi^2 N),
    # so the partial product is at most sin(y)/y times exp(2 y^2/(pi^2 N)).
    nmax = 80
    for y0 in ("0.5", "1.2", "2.5"):
        y = iv.mpf(y0)
        prod = iv.mpf(1)
        for j in range(1, nmax + 1):
            prod *= 1 + y ** 2 / (iv.pi ** 2 * iv.mpf(j) ** 2)
        tail = iv.exp(y ** 2 / (iv.pi ** 2 * nmax))
        closed = (iv.exp(y) - iv.exp(-y)) / (2 * y)
        if not (prod.b <= closed.a and closed.b <= (prod * tail).a):
            fail("matsubara_sinh", f"y={y0} prod={prod} closed={closed} tail={tail}")
        sprod = iv.mpf(1)
        for j in range(1, nmax + 1):
            sprod *= 1 - y ** 2 / (iv.pi ** 2 * iv.mpf(j) ** 2)
        sclosed = iv.sin(y) / y
        stail = iv.exp(2 * y ** 2 / (iv.pi ** 2 * nmax))
        if not (sclosed.b <= sprod.a and sprod.b <= (sclosed * stail).a):
            fail("matsubara_sin", f"y={y0} prod={sprod} closed={sclosed} tail={stail}")
    check("matsubara_products", True)


def main():
    release = Path(__file__).resolve().parents[1] / "config/release.json"
    if release.is_file():
        print(f"Workflow: {json.loads(release.read_text())['version']}")
    print("tool: mpmath.iv")
    print(f"dps: {iv.dps}")
    print("checks: interval enclosures")
    sinc_gap()
    kink_action()
    eckart_bounds()
    quartic_near()
    hill_algebra()
    matsubara_products()
    print("PASS all")


if __name__ == "__main__":
    main()
