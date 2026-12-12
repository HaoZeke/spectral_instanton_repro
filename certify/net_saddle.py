"""Interval check of the Eckart next-order transmission remainder.

mpmath.iv encloses the comparison. A failing enclosure aborts the run.
The dependency is declared in certify/requirements.txt.
"""

try:
    from mpmath import iv, mp
except ImportError as error:
    raise SystemExit(
        "mpmath is required for certify/net_saddle.py; see certify/requirements.txt"
    ) from error

mp.dps = 80


def fail(name, detail):
    raise SystemExit(f"FAIL {name}: {detail}")


def check(name, cond, detail=""):
    if not cond:
        fail(name, detail)
    if detail:
        print(f"PASS {name} {detail}")
    else:
        print(f"PASS {name}")


def loss(name, detail):
    print(f"LOSS {name} {detail}")


def phi_gap(alpha):
    """Lagrange remainder of sqrt(1-u) after the linear term, times alpha."""
    u = iv.pi ** 2 / (4 * alpha ** 2)
    base = 1 - u
    return alpha * u ** 2 * (base ** iv.mpf("-1.5")) / 8


def sinh_iv(value):
    return (iv.exp(value) - iv.exp(-value)) / 2


def cosh_iv(value):
    return (iv.exp(value) + iv.exp(-value)) / 2


def connection(alpha, energy_ratio, w2):
    gamma = alpha * iv.sqrt(energy_ratio)
    phi = alpha + w2 / 2
    # N = sinh^2(gamma) / (sinh^2(gamma) + cosh^2(phi))
    s = sinh_iv(gamma) ** 2
    c = cosh_iv(phi) ** 2
    return s / (s + c)


def exact(alpha, energy_ratio):
    gamma = alpha * iv.sqrt(energy_ratio)
    phi = iv.sqrt(alpha ** 2 - iv.pi ** 2 / 4)
    s = sinh_iv(gamma) ** 2
    c = cosh_iv(phi) ** 2
    return s / (s + c)


def identities(alpha_value):
    alpha = iv.mpf(alpha_value)
    # W2 = -pi^2/(4 alpha). The same constant is -pi omega / (8 V)
    # when alpha = 2 pi V / omega.
    v = iv.mpf(1)
    omega = 2 * iv.pi * v / alpha
    series = -iv.pi ** 2 / (4 * alpha)
    curvature = -iv.pi * omega / (8 * v)
    if not (series.a <= curvature.b and curvature.a <= series.b):
        fail("eckart_w2_identity", f"alpha={alpha_value} {series} vs {curvature}")
    gap = phi_gap(alpha)
    phi_n = alpha + series / 2
    phi_e = iv.sqrt(alpha ** 2 - iv.pi ** 2 / 4)
    delta = phi_n - phi_e
    if delta.a < 0 or delta.b > gap.b:
        fail("lagrange_phi", f"alpha={alpha_value} delta {delta} gap {gap}")
    # |dN/dphi| <= 1/2, so |dN| <= gap/2.
    bound = gap / 2
    worst = iv.mpf(0)
    ratio = iv.mpf("1e-6")
    while ratio < 4:
        nlo = connection(alpha, ratio, series)
        truth = exact(alpha, ratio)
        err = abs(nlo - truth)
        if err.a < 0 or err.b > bound.b:
            fail(
                "probability_remainder",
                f"alpha={alpha_value} E/V={ratio} err {err} bound {bound}",
            )
        if err.b > worst:
            worst = err.b
        ratio *= iv.mpf("1.7")
    check(
        f"eckart_remainder_{alpha_value}",
        True,
        f"worst |dN| {worst} bound {bound}",
    )


def log_shift(alpha_value):
    # Deep under the barrier |d ln N / d phi| <= 2, so |d ln N| <= 2 |d phi|.
    alpha = iv.mpf(alpha_value)
    gap = phi_gap(alpha)
    allowance = 2 * gap
    series = -iv.pi ** 2 / (4 * alpha)
    ratio = iv.mpf("0.2")
    nlo = connection(alpha, ratio, series)
    truth = exact(alpha, ratio)
    shift = abs(iv.log(nlo) - iv.log(truth))
    if shift.b > allowance.b:
        fail("log_shift", f"alpha={alpha_value} {shift} vs {allowance}")
    check(f"log_shift_{alpha_value}", True, f"shift {shift} allowance {allowance}")


def eckart_action_references():
    """Print the closed-form rows consumed by the Rust contour tests."""
    saved = mp.dps
    mp.dps = 80
    alpha = mp.mpf(12)
    fractions = (
        ("1e-5", mp.mpf("1e-5")),
        ("0.001", mp.mpf("0.001")),
        ("0.05", mp.mpf("0.05")),
        ("0.25", mp.mpf("0.25")),
        ("0.5", mp.mpf("0.5")),
        ("2/3", mp.mpf(2) / 3),
        ("0.8", mp.mpf("0.8")),
        ("0.95", mp.mpf("0.95")),
        ("0.999", mp.mpf("0.999")),
        ("1-1e-10", mp.mpf(1) - mp.mpf("1e-10")),
        ("1", mp.mpf(1)),
        ("1.next_up", mp.mpf(1) + mp.mpf(2) ** -52),
        ("1+1e-14", mp.mpf(1) + mp.mpf("1e-14")),
        ("1.1", mp.mpf("1.1")),
        ("1.5", mp.mpf("1.5")),
        ("2", mp.mpf(2)),
        ("16", mp.mpf(16)),
    )
    try:
        for label, fraction in fractions:
            w0 = 2 * alpha * (1 - mp.sqrt(fraction))
            print(f"ECKART_ACTION_REFERENCE {label} {mp.nstr(w0, 80)}")
        w2 = -(mp.pi**2) / (4 * alpha)
        print(f"ECKART_W2_REFERENCE {mp.nstr(w2, 80)}")
    finally:
        mp.dps = saved


def closer(previous, root):
    if previous is None or abs(previous - root) <= abs(previous + root):
        return root
    return -root


def elliptic_mu(focus, limit):
    if abs(focus) == 0:
        return None
    mu = abs(mp.acosh(limit / focus).real)
    if mu > 0:
        return mu
    return None


def clearance_ellipse(focus, limits):
    """Confocal semi-axes at half the distance to the nearest singularity."""
    nearest = None
    chosen = None
    for limit in limits:
        mu = elliptic_mu(focus, limit)
        if mu is not None and (nearest is None or mu < nearest):
            nearest = mu
            chosen = limit
    if nearest is None:
        fail("clearance", "no pole or complex turning point")
    mu = nearest / 2
    semi = abs(focus)
    long = semi * mp.cosh(mu)
    short = semi * mp.sinh(mu)
    if abs(focus.real) > abs(focus.imag):
        axes = long, short
    else:
        axes = short, long
    radius = chosen.real ** 2 / axes[0] ** 2 + chosen.imag ** 2 / axes[1] ** 2
    if not (radius > 1):
        fail("clearance", f"ellipse reaches {chosen}")
    return axes


def gaussian_limits(turning, below):
    base = turning ** 2 if below else -(turning ** 2)
    limits = []
    for sign in (1, -1):
        root = mp.sqrt(base + 2 * mp.pi * 1j * sign)
        limits.extend((root, -root))
    return limits


def gaussian_ellipse(height, energy):
    below = energy < height
    turning = mp.sqrt(mp.log(height / energy) if below else mp.log(energy / height))
    focus = turning if below else 1j * turning
    along, across = clearance_ellipse(focus, gaussian_limits(turning, below))
    return along, across, below


def gaussian_integrals(height, energy, mass):
    """One closed contour. The second return is W2 and the third is W4."""
    a, b, below = gaussian_ellipse(height, energy)
    panels = 32
    previous = None
    while True:
        step = 2 * mp.pi / panels
        branch = None
        w0 = mp.mpc(0)
        w2 = mp.mpc(0)
        w4 = mp.mpc(0)
        for index in range(panels):
            theta = step * index
            q = a * mp.cos(theta) + 1j * b * mp.sin(theta)
            dq = (-a * mp.sin(theta) + 1j * b * mp.cos(theta)) * step
            value = height * mp.e ** (-q * q)
            q2 = q * q
            q3 = q2 * q
            q4 = q2 * q2
            slope = value * (-2 * q)
            curve = value * (4 * q2 - 2)
            third = value * (12 * q - 8 * q3)
            fourth = value * (16 * q4 - 48 * q2 + 12)
            scale = 2 * mass
            level = (value - energy) * scale
            principal = mp.sqrt(level)
            root = closer(branch, principal)
            branch = root
            w0 += root * dq
            w2 += (scale * slope) ** 2 / root ** 5 * dq / 32
            d1 = slope * scale
            d2 = curve * scale
            d3 = third * scale
            d4 = fourth * scale
            numerator = (
                64 * level ** 3 * d4
                - 448 * level ** 2 * d1 * d3
                - 304 * level ** 2 * d2 ** 2
                + 1768 * level * d1 ** 2 * d2
                - 1105 * d1 ** 4
            )
            w4 += numerator / (2048 * root ** 11) * dq
        if (below and w0.real < 0) or ((not below) and w0.real > 0):
            w0, w2, w4 = -w0, -w2, -w4
        if previous is not None:
            change = sum(
                (
                    abs(w0 - previous[0]),
                    abs(w2 - previous[1]),
                    abs(w4 - previous[2]),
                )
            )
            older = previous[3]
            if change == 0:
                fail("gaussian_contour", f"E={energy} stagnated before a remainder was proved")
            if older is not None and older > change > 0:
                ratio = change / older
                tail = change * ratio / (1 - ratio)
                # W0, W2, and W4 are independent convergence components, so
                # both their changes and absolute roundoff scales add.
                roundoff = panels * mp.eps * sum((abs(w0), abs(w2), abs(w4)))
                if tail <= roundoff:
                    return w0.real, w2.real, w4.real
            previous = (w0, w2, w4, change)
        else:
            previous = (w0, w2, w4, None)
        panels *= 2
        if panels * mp.eps >= 1:
            fail("gaussian_contour", f"E={energy} did not reach roundoff")


def comparison(w0, w2):
    """Mapped transmission, or None when the comparison domain is empty."""
    if not (w2 < 0):
        return None
    alpha = -mp.pi ** 2 / (4 * w2)
    gamma = alpha - w0 / 2
    if not (alpha > mp.pi / 2 and gamma > 0):
        return None
    phi = mp.sqrt(alpha ** 2 - mp.pi ** 2 / 4)
    sinh = mp.sinh(gamma) ** 2
    cosh = mp.cosh(phi) ** 2
    return sinh / (sinh + cosh)


def discrepancy(w2, w4):
    """Unmatched fourth-order phase integral, W4 - W2^3/pi^2."""
    return w4 - w2 ** 3 / mp.pi ** 2


def numerov(height, energy, box, step):
    """Backward Numerov with a fourth-order one-sided derivative.

    The stencil `(-25, 48, -36, 16, -3) / (12 h)` matches the design
    order of Numerov, so successive steps shrink by 16.
    """
    wave = mp.sqrt(2 * energy)
    count = int(mp.floor(2 * box / step)) + 1
    if count < 6:
        fail("numerov", "the box does not hold a fourth-order stencil")
    step = 2 * box / (count - 1)

    def curvature(x):
        return 2 * (height * mp.e ** (-x * x) - energy)

    previous = mp.e ** (1j * wave * box)
    current = mp.e ** (1j * wave * (box - step))
    ring = [previous, current]
    x = box - step
    squared = step * step
    for _ in range(count - 2):
        left = x + step
        right = x - step
        a0 = 1 - squared * curvature(left) / 12
        a1 = 1 + 5 * squared * curvature(x) / 12
        a2 = 1 - squared * curvature(right) / 12
        nxt = (2 * a1 * current - a0 * previous) / a2
        previous, current = current, nxt
        ring.append(current)
        if len(ring) > 5:
            del ring[0]
        x = right
    if len(ring) < 5:
        fail("numerov", "the march did not fill the derivative stencil")
    end_value, p1, p2, p3, p4 = ring[-1], ring[-2], ring[-3], ring[-4], ring[-5]
    derivative = (-25 * end_value + 48 * p1 - 36 * p2 + 16 * p3 - 3 * p4) / (12 * step)
    incoming = mp.e ** (-1j * wave * (-box)) * (
        end_value + derivative / (1j * wave)
    ) / 2
    return 1 / abs(incoming) ** 2


def oracle(height, energy, mapped, kemble):
    box = mp.mpf(8)
    step = mp.mpf("0.04")
    samples = []
    while True:
        samples.append(numerov(height, energy, box, step))
        if len(samples) >= 3:
            coarse = abs(samples[-3] - samples[-2])
            fine = abs(samples[-2] - samples[-1])
            if fine == 0:
                return samples[-1], mp.mpf(0)
            ratio = coarse / fine
            bar = fine / 15
            truth = samples[-1]
            separation = abs(abs(mapped - truth) - abs(kemble - truth))
            # A fourth-order step shrinks by 16 when h is halved. The window
            # 8..32 is the two neighboring powers of two around that factor.
            if 8 <= ratio <= 32 and bar < separation:
                return truth, bar
        step /= 2
        if step < box * mp.sqrt(mp.eps):
            fail("numerov", f"E/V={energy / height} left the fourth-order regime")


RECORDED = {
    "0.5": (
        "4.995951434278297034",
        "-0.27068952137295156065",
        "-0.0059239675372147624398",
    ),
    "0.35": (
        "6.8334859174082403005",
        "-0.30924123800898614744",
        "-0.011626250452531745439",
    ),
    "0.245": (
        "8.3008461570069516776",
        "-0.35294903792893301163",
        "-0.022308033900114568958",
    ),
    "0.1715": (
        "9.4722845440753885253",
        "-0.40254285394873567512",
        "-0.042084265959803283654",
    ),
}


def dense_fractions():
    values = [mp.mpf(k) / 100 for k in range(10, 71)]
    values.extend(
        (
            mp.mpf("0.197"),
            mp.mpf("0.209"),
            mp.mpf("0.219"),
            mp.e ** (-mp.mpf("0.5")),
        )
    )
    return values


def gamma_of(w0, w2):
    alpha = -mp.pi ** 2 / (4 * w2)
    return alpha - w0 / 2


def domain_edge(height, mass):
    """Energy ratio where gamma(E) = 0, by bisection on the contour integrals."""
    saved = mp.dps
    mp.dps = 20
    lo = mp.mpf("0.05")
    hi = mp.mpf("0.20")
    try:
        return _domain_edge(height, mass, lo, hi)
    finally:
        mp.dps = saved


def _domain_edge(height, mass, lo, hi):
    while hi - lo > hi * mp.eps * 8:
        mid = (lo + hi) / 2
        w0, w2, _w4 = gaussian_integrals(height, mid * height, mass)
        if gamma_of(w0, w2) > 0:
            hi = mid
        else:
            lo = mid
    return hi


def gaussian_oracle():
    mp.dps = 25
    height = mp.mpf(4)
    mass = mp.mpf(1)
    edge = domain_edge(height, mass)
    check(
        "gaussian_domain_edge",
        mp.mpf("0.10") < edge < mp.mpf("0.13"),
        f"gamma = 0 at E/V0 = {edge}",
    )
    saw_refusal = False
    saw_loss = False
    saw_interval = False
    interval_wins = 0
    first_w2 = None
    last_w2 = None
    for fraction in dense_fractions():
        energy = fraction * height
        w0, w2, w4 = gaussian_integrals(height, energy, mass)
        delta = discrepancy(w2, w4)
        mapped = comparison(w0, w2)
        corrected = comparison(w0 + delta, w2)
        kemble = 1 / (1 + mp.e ** w0)
        in_interval = mp.mpf("0.197") <= fraction <= mp.mpf("0.219")
        if in_interval:
            saw_interval = True
        if mapped is None or corrected is None:
            if mapped is not None or corrected is not None:
                fail(
                    "gaussian_domain",
                    f"E/V={fraction} the three comparisons did not refuse together",
                )
            if fraction < edge:
                saw_refusal = True
            else:
                fail(
                    "gaussian_domain",
                    f"E/V={fraction} refused above the derived edge {edge}",
                )
            check(
                f"gaussian_domain_{fraction}",
                mapped is None and corrected is None and fraction < edge,
                f"E/V={fraction} gamma<=0 domain refusal",
            )
            continue
        if fraction < edge:
            fail("gaussian_domain", f"E/V={fraction} was accepted below {edge}")
        truth, bar = oracle(height, energy, corrected, kemble)
        corrected_gap = abs(corrected - truth)
        kemble_gap = abs(kemble - truth)
        beats = corrected_gap + bar < kemble_gap
        detail = (
            f"E/V={fraction} w2 {w2} delta {delta} "
            f"corrected_gap {corrected_gap} kemble_gap {kemble_gap}"
        )
        if beats:
            if in_interval:
                interval_wins += 1
            check(f"gaussian_{fraction}", beats, detail)
        else:
            saw_loss = True
            loss(f"gaussian_{fraction}", detail)
            if fraction >= mp.mpf("0.15"):
                fail(
                    f"gaussian_{fraction}",
                    "a loss to Kemble outside the near-edge band is not expected",
                )
        first_w2 = w2 if first_w2 is None else first_w2
        last_w2 = w2
    if not saw_refusal:
        fail("gaussian_low", "no energy below the gamma = 0 edge was refused")
    if not saw_loss:
        fail("gaussian_loss", "a loss to Kemble was not reported")
    if not saw_interval or interval_wins < 3:
        fail(
            "gaussian_interval",
            f"the phase correction did not beat Kemble on [0.197, 0.219] ({interval_wins})",
        )
    moved = first_w2 is not None and abs(first_w2 - last_w2) > 0
    if not moved:
        fail("gaussian_energy", "W2 did not change with energy")
    check("gaussian_energy", moved, f"{first_w2} -> {last_w2}")
    mp.dps = 40
    for label, expected in RECORDED.items():
        energy = mp.mpf(label) * height
        w0, w2, w4 = gaussian_integrals(height, energy, mass)
        row_ok = True
        for got, text in ((w0, expected[0]), (w2, expected[1]), (w4, expected[2])):
            gap = abs(got - mp.mpf(text))
            row_ok = row_ok and gap <= mp.mpf("1e-12")
            if not row_ok:
                fail("gaussian_row", f"E/V={label} {got} vs {text} gap {gap}")
        check(f"gaussian_row_{label}", row_ok, "gap within 1e-12")


if __name__ == "__main__":
    for opacity in (8, 12, 20):
        identities(opacity)
        log_shift(opacity)
    eckart_action_references()
    gaussian_oracle()
    print("CMD python3 certify/net_saddle.py")
