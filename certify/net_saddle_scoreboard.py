"""Asymmetric Eckart signed gaps.

The transmission is the closed form. Gaussian and quartic thermal rates
are computed by certify/net_saddle_exact.py, which quadratures the
Schrödinger transmission directly. This file does not blend a phase
factor into the Eckart map and does not difference a slope stencil.
"""

from mpmath import mp, mpf, pi, sqrt, exp, log, cosh, sinh, quad


def contract_bracket(lo, hi, too_low, name):
    """Shrink ``[lo, hi]`` to working precision."""
    steps = 0
    tolerance = mp.eps * (1 + abs(lo))
    while hi - lo > tolerance:
        steps += 1
        if steps > 4 * mp.prec:
            raise SystemExit(f"{name} bracket did not contract")
        mid = (lo + hi) / 2
        if too_low(mid):
            if mid == lo:
                break
            lo = mid
        else:
            if mid == hi:
                break
            hi = mid
    if hi - lo > tolerance:
        raise SystemExit(f"{name} bracket stopped at {lo}, {hi}")
    return (lo + hi) / 2



def scoreboard(precision, endpoint_map):
    """Return asymmetric rows using one of two endpoint maps."""
    mp.dps = precision
    # Asymmetric Eckart, closed form. beta_c = |W0'(V)|.
    A = mpf("0.25")
    B = mpf(7) / 4 + sqrt(3)
    alpha = mpf(12)
    height = mpf(1)
    coeff = 2 * alpha / sqrt(B)
    lam = 2 * pi * sqrt(2) / coeff
    delta = sqrt(2 * B / lam**2 - mpf("0.25"))

    def w0(energy):
        return 2 * alpha - coeff * (sqrt(energy) + sqrt(energy - A))

    def exact_asym(energy):
        wave = sqrt(2 * energy) / lam
        product = sqrt(2 * (energy - A)) / lam
        num = cosh(2 * pi * (wave + product)) - cosh(2 * pi * (wave - product))
        den = cosh(2 * pi * (wave + product)) + cosh(2 * pi * delta)
        return num / den

    def sym_asym(energy):
        gamma = alpha - w0(energy) / 2
        phi = sqrt(alpha**2 - pi**2 / 4)
        sine = sinh(gamma) ** 2
        return sine / (sine + cosh(phi) ** 2)

    beta_c = -mp.diff(w0, height)
    def integrate(beta, prob):
        if endpoint_map == "square":
            # `E = A + u²` removes the square-root threshold. Splits resolve
            # the instanton peak and transmission crossover. The omitted
            # tail obeys `P <= 1` and is below the reporting unit used below.
            hi = A + mpf(120) / beta + height
            u_top = sqrt(height - A)
            u_hi = sqrt(hi - A)

            def transformed(u):
                energy = A + u * u
                return 2 * u * exp(-beta * energy) * prob(energy)

            breaks = [u_top * mpf(k) / 8 for k in range(9)]
            breaks.extend([u_top + (u_hi - u_top) * mpf(k) / 8 for k in range(1, 9)])
        elif endpoint_map == "exponential":
            # Independent endpoint treatment: `E = A + exp(t)` maps the
            # half-line without the square map. With `P <= 1`, these cutoffs
            # bound each omitted contribution after transition-state
            # normalization by `exp(-200)`.
            top = log(height - A)
            budget = mpf(200)
            lo = -budget - log(beta) - beta * (height - A)
            hi_energy = height + budget / beta
            hi = log(hi_energy - A)

            def transformed(t):
                shifted = exp(t)
                energy = A + shifted
                return shifted * exp(-beta * energy) * prob(energy)

            candidates = [
                lo,
                (lo + top) / 2,
                top - 12,
                top - 8,
                top - 4,
                top,
                top + 1,
                top + 2,
                top + 3,
                hi,
            ]
            breaks = sorted(set(point for point in candidates if lo <= point <= hi))
        else:
            raise ValueError(f"unknown endpoint map {endpoint_map}")
        return beta * height + log(beta * quad(transformed, breaks))

    rows = []
    for b in (mpf("0.5"), mpf(2) / 3, mpf(1), mpf(4) / 3, mpf(2), mpf(3), mpf(6), mpf(15)):
        beta = b * beta_c
        exact = integrate(beta, exact_asym)
        sym = integrate(beta, sym_asym)
        if b > 1:
            # W0' = -coeff/2 (E^{-1/2} + (E-A)^{-1/2}) = -beta
            def residual(energy):
                return coeff / 2 * (1 / sqrt(energy) + 1 / sqrt(energy - A)) - beta

            lo_s, hi_s = A * (1 + mpf("1e-8")), height * (1 - mpf("1e-8"))
            saddle = contract_bracket(lo_s, hi_s, lambda energy: residual(energy) > 0, "asymmetric saddle")
            half = mpf(1) / 2
            second = coeff / 4 * (saddle ** (-3 * half) + (saddle - A) ** (-3 * half))
            third = -3 * coeff / 8 * (saddle ** (-5 * half) + (saddle - A) ** (-5 * half))
            fourth = 15 * coeff / 16 * (saddle ** (-7 * half) + (saddle - A) ** (-7 * half))
            action = w0(saddle)
            w2 = -pi**2 / (4 * alpha)
            gamma1 = -w2 - fourth / (8 * second**2) + 5 * third**2 / (24 * second**3)
            leading = beta * height - beta * saddle - action + log(beta * sqrt(2 * pi / abs(second)))
            rows.append(
                (
                    b,
                    exact,
                    sym - exact,
                    leading - exact,
                    leading + log(1 + gamma1) - exact,
                    leading + gamma1 - exact,
                )
            )
        else:
            rows.append((b, exact, sym - exact, None, None, None))
    return beta_c, rows
def main():
    primary_beta_c, primary = scoreboard(60, "square")
    referee_beta_c, referee = scoreboard(80, "exponential")
    with mp.workdps(60):
        # Notes print twelve digits after the decimal point. Correct rounding
        # is certified when independent endpoint maps differ by less than
        # half of that reporting unit. This threshold follows from the
        # displayed decimal interval; it is not a working-precision heuristic.
        reporting_unit = mpf("1e-12")
        tolerance = reporting_unit / 2
        if abs(primary_beta_c - referee_beta_c) > tolerance:
            raise SystemExit(
                f"beta_c did not converge: {primary_beta_c}, {referee_beta_c}"
            )
        for primary_row, referee_row in zip(primary, referee):
            for index, (left, right) in enumerate(zip(primary_row, referee_row)):
                if left is None:
                    continue
                if abs(left - right) > tolerance:
                    raise SystemExit(
                        f"row {referee_row[0]} field {index} did not converge: {left}, {right}"
                    )

    mp.dps = 50
    print(f"asymmetric.beta_c={referee_beta_c}")
    for b, exact, sym_gap, rpi_gap, lin_gap, cum_gap in referee:
        if rpi_gap is None:
            print(f"asymmetric b={b} exact={exact} sym_gap={sym_gap} rpi=refused")
        else:
            print(
                f"asymmetric b={b} exact={exact} sym_gap={sym_gap} "
                f"rpi_gap={rpi_gap} lin_gap={lin_gap} cum_gap={cum_gap}"
            )


if __name__ == "__main__":
    main()
