"""Generate the symmetric and asymmetric Eckart accuracy scoreboards.

The normalization is V^‡ = 1, hbar = 1, and opacity gamma = 12.  The
asymmetric Rosen-Morse/Eckart barrier has product asymptote A = 1/4 and
B = 7/4 + sqrt(3).  All quadratures and saddle coefficients are evaluated
with 90-decimal mpmath arithmetic.
"""

from mpmath import mp


mp.dps = 90
GAMMA = mp.mpf(12)
BAR = mp.mpf("1e-4")
ROWS = (mp.mpf(4) / 3, mp.mpf(2), mp.mpf(3), mp.mpf(6), mp.mpf(15))


def bisect_saddle(derivative, low, high):
    for _ in range(400):
        middle = (low + high) / 2
        if derivative(middle) > 0:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def model(asymptote):
    barrier_shape = 2 - asymptote + 2 * mp.sqrt(1 - asymptote)
    length = GAMMA / (mp.pi * mp.sqrt(barrier_shape))
    delta = mp.sqrt((GAMMA / mp.pi) ** 2 - mp.mpf(1) / 4)
    beta_c = mp.pi * length * (1 + 1 / mp.sqrt(1 - asymptote))

    def transmission(energy):
        if energy <= asymptote:
            return mp.mpf(0)
        left = length * mp.sqrt(energy)
        right = length * mp.sqrt(energy - asymptote)
        total = 2 * mp.pi * (left + right)
        difference = 2 * mp.pi * (left - right)
        langer = 2 * mp.pi * delta
        return (mp.cosh(total) - mp.cosh(difference)) / (
            mp.cosh(total) + mp.cosh(langer)
        )

    def action(energy):
        return 2 * mp.pi * (
            GAMMA / mp.pi
            - length * mp.sqrt(energy)
            - length * mp.sqrt(energy - asymptote)
        )

    def kemble(energy):
        return 1 / (1 + mp.exp(action(energy)))

    return barrier_shape, beta_c, transmission, action, kemble


def thermal_integral(beta, asymptote, transmission):
    midpoint = (asymptote + 1) / 2
    return mp.quad(
        lambda energy: beta
        * mp.exp(beta * (1 - energy))
        * transmission(energy),
        [asymptote, midpoint, 1, 2, mp.inf],
    )


def row(asymptote, b):
    _, beta_c, transmission, action, kemble = model(asymptote)
    beta = b * beta_c

    def exponent(energy):
        return beta * (1 - energy) - action(energy)

    saddle = bisect_saddle(
        lambda energy: mp.diff(exponent, energy), asymptote, mp.mpf(1)
    )
    curvature = -mp.diff(exponent, saddle, 2)
    leading = beta * mp.exp(exponent(saddle)) * mp.sqrt(2 * mp.pi / curvature)
    exact = thermal_integral(beta, asymptote, transmission)
    kemble_rate = thermal_integral(beta, asymptote, kemble)

    # Write the exponent as gamma*phi.  The first Laplace coefficient is
    # phi''''/(8 q^2) + 5 phi'''^2/(24 q^3), q = -phi''.  The Langer shift
    # contributes pi^2/4.  Their sum divided by gamma is hbar*Gamma_1.
    phi = lambda energy: exponent(energy) / GAMMA
    q = -mp.diff(phi, saddle, 2)
    coefficient = (
        mp.pi**2 / 4
        + mp.diff(phi, saddle, 4) / (8 * q**2)
        + 5 * mp.diff(phi, saddle, 3) ** 2 / (24 * q**3)
    )
    gamma_1 = coefficient / GAMMA

    logs = (
        mp.log(exact),
        mp.log(leading),
        mp.log(kemble_rate),
        mp.log(leading) + mp.log1p(gamma_1),
        mp.log(leading) + gamma_1,
    )
    return logs, gamma_1


def signed_rate_error(approximation, exact):
    return 100 * mp.expm1(approximation - exact)


def emit(title, asymptote):
    print(f"## {title}")
    print()
    print(
        "| b | exact ln kappa | leading ln kappa (rate err) "
        "| Kemble ln kappa (rate err) | linear ln kappa (rate err) "
        "| cumulant ln kappa (rate err) | cumulant gap / 1e-4 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for b in ROWS:
        logs, _ = row(asymptote, b)
        exact, leading, kemble, linear, cumulant = logs
        fields = []
        for value in (leading, kemble, linear, cumulant):
            error = signed_rate_error(value, exact)
            fields.append(f"{mp.nstr(value, 16)} ({mp.nstr(error, 10)}%)")
        gap_units = abs(cumulant - exact) / BAR
        print(
            f"| {mp.nstr(b, 8)} | {mp.nstr(exact, 42)} | "
            + " | ".join(fields)
            + f" | {mp.nstr(gap_units, 10)} |"
        )
    print()
    print("Gamma1 by row:")
    print(
        ", ".join(
            f"{mp.nstr(b, 8)}: {mp.nstr(row(asymptote, b)[1], 16)}"
            for b in ROWS
        )
    )
    print()


def main():
    emit("Symmetric Eckart, gamma=12", mp.mpf(0))
    emit("Asymmetric Eckart, A=0.25, gamma=12", mp.mpf("0.25"))


if __name__ == "__main__":
    main()
