"""Interval checks for the action bounds.

mpmath.iv encloses every certified comparison. A failing enclosure aborts the run.
"""

import pathlib
import subprocess

from mpmath import iv, mpf, mp

mp.dps = 50


def fail(name, detail):
    raise SystemExit(f"FAIL {name}: {detail}")


def check(name, cond, detail=""):
    if not cond:
        fail(name, detail)
    print(f"PASS {name}")


def kit_hash(name):
    root = pathlib.Path(__file__).resolve().parents[1]
    path = root / name
    if path.is_file():
        return path.read_text().strip()
    revisions = {"TIP": "HEAD", "TREE": "HEAD^{tree}"}
    if name in revisions:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", revisions[name]],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            fail("kit", f"missing {name}; git fallback failed: {error}")
    fail("kit", f"missing {name} and not in a git checkout")


def sinc_gap():
    # Zero-width intervals: each sample is a correctly rounded enclosure.
    # The Lean theorem `sinc_gap` is the statement for every real u.
    worst = mpf(0)
    for i in range(1, 2501):
        step = iv.mpf(i) * iv.mpf("0.002")
        gap = 1 - iv.sin(step) ** 2 / step ** 2
        upper = step ** 2 / 3
        if gap.a < 0 or gap.b > upper.a:
            fail("sinc_gap", f"u={step} gap={gap} upper={upper}")
        slack = upper.a - gap.b
        if slack < worst:
            worst = slack
    # Large phase: 1 - sinc^2 <= 1 <= u^2/3.
    for u0 in ("4", "10", "20"):
        step = iv.mpf(u0)
        gap = 1 - (iv.sin(step) / step) ** 2
        if gap.a < 0 or gap.b > (step ** 2 / 3).a:
            fail("sinc_gap_large", f"u={u0}")
    check("sinc_gap", True, f"worst slack {worst}")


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
        if not (reduced.b <= 0 and reduced.a >= (-alpha * delta ** 2).a):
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
        if not (prod.a <= closed.b and closed.a <= (prod * tail).b):
            fail("matsubara_sinh", f"y={y0} prod={prod} closed={closed} tail={tail}")
        sprod = iv.mpf(1)
        for j in range(1, nmax + 1):
            sprod *= 1 - y ** 2 / (iv.pi ** 2 * iv.mpf(j) ** 2)
        sclosed = iv.sin(y) / y
        stail = iv.exp(2 * y ** 2 / (iv.pi ** 2 * nmax))
        if not (sclosed.a <= sprod.b and sprod.a <= (sclosed * stail).b):
            fail("matsubara_sin", f"y={y0} prod={sprod} closed={sclosed} tail={stail}")
    check("matsubara_products", True)


def main():
    print(f"HEAD {kit_hash('TIP')}")
    print(f"TREE {kit_hash('TREE')}")
    print("CMD python3 certify/certify_action.py")
    print("tool: mpmath.iv")
    print("dps: 50")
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
