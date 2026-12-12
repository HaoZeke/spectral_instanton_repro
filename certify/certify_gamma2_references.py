"""Independent high-precision Gamma2 reference calculations.

This script checks analytic inequalities and mpmath reference values.  The Rust
unit tests exercise the production implementation.
"""

import random

from mpmath import mp


mp.dps = 100


def temple_gap(low, high, coupling):
    determinant = low * high - coupling * coupling
    if low <= 0 or high <= 0 or coupling < 0 or determinant <= 0:
        return None
    discriminant = mp.sqrt((high - low) ** 2 + 4 * coupling**2)
    return 2 * determinant / (low + high + discriminant)


def exact_gap(low, high, coupling):
    matrix = mp.matrix([[low, coupling], [coupling, high]])
    return min(abs(value) for value in mp.eigsy(matrix, eigvals_only=True))


def static_parts(x, beads, beta):
    x = mp.mpf(x)
    dt = beta / beads
    v2 = 3 * x**2 - 8 * x + 3
    v3 = 6 * x - 8
    v4 = mp.mpf(6)
    eigenvalues = [
        4 * mp.sin(mp.pi * k / beads) ** 2 / dt + dt * v2
        for k in range(beads)
    ]

    def green(separation):
        return (
            sum(
                mp.cos(2 * mp.pi * k * separation / beads) / eigenvalues[k]
                for k in range(beads)
            )
            / beads
        )

    g0 = green(0)
    return (
        -dt * v4 * beads * g0**2 / 8,
        dt * v3**2 * beads * g0**2 / (8 * v2),
        dt**2 * v3**2 * beads
        * sum(green(separation) ** 3 for separation in range(beads))
        / 12,
    )


def eckart_correction(mass, width, height, b):
    gamma = mp.pi * mp.sqrt(2 * mass * width**2 * height)
    beta = b * gamma / height
    barrier = mp.cosh(mp.pi * mp.sqrt(8 * mass * height * width**2 - 1) / 2)

    def log_integrand(y):
        if y == 0:
            return mp.ninf
        energy = height * y**2
        wave = mp.sqrt(2 * mass * energy)
        log_transmission = -mp.log1p(
            (barrier / mp.sinh(mp.pi * wave * width)) ** 2
        )
        return mp.log(2 * height * y) + log_transmission - beta * energy

    saddle = 1 / b
    peak = log_integrand(saddle)
    scaled = mp.quad(
        lambda y: mp.exp(log_integrand(y) - peak),
        [0, saddle, 1, mp.inf],
    )
    log_integral = peak + mp.log(scaled)
    exact = mp.log(beta) + beta * height + log_integral
    action = -gamma * (b - 1) ** 2 / b
    kinetic = 2 * gamma * (b - 1) / b
    semiclassical = mp.log(2 * mp.pi * kinetic) / 2 - action
    return exact - semiclassical


def main():
    reviewed = temple_gap(mp.mpf(1), mp.mpf(2), mp.sqrt(mp.mpf("0.5")))
    expected = (mp.mpf(3) - mp.sqrt(3)) / 2
    assert mp.almosteq(reviewed, expected)
    assert mp.mpf("0.75") > expected

    rng = random.Random(0x6A09E667F3BCC909)
    old_violations = 0
    for _ in range(20_000):
        low = mp.power(10, mp.mpf(4 * rng.random() - 2))
        high = mp.power(10, mp.mpf(4 * rng.random() - 2))
        coupling = mp.mpf(rng.random()) * mp.mpf("0.999") * mp.sqrt(low * high)
        bound = temple_gap(low, high, coupling)
        truth = exact_gap(low, high, coupling)
        arithmetic = 128 * mp.eps * (low + high + coupling + truth)
        assert bound is not None and bound <= truth + arithmetic
        old_bound = min(low, high) - coupling**2 / max(low, high)
        if old_bound > truth:
            old_violations += 1
    assert old_violations > 0

    beta = mp.mpf("0.005")
    path_128 = static_parts(3, 128, beta)
    vacuum_128 = static_parts(0, 128, beta)
    expected_path = (
        mp.mpf("-4.166770827365907"),
        mp.mpf("11.57436340934977"),
        mp.mpf("7.716049383439906"),
    )
    expected_vacuum = (
        mp.mpf("-16.6668749876747278792671644029"),
        mp.mpf("59.2599999561768102373943623213"),
        mp.mpf("39.5061728404326611113923554769"),
    )
    for value, expected_value in zip(path_128, expected_path):
        assert mp.almosteq(value, expected_value, rel_eps=mp.mpf("2e-14"))
    for value, expected_value in zip(vacuum_128, expected_vacuum):
        assert mp.almosteq(value, expected_value, rel_eps=mp.mpf("2e-14"))
    coarse = sum(path_128) - sum(vacuum_128)
    fine = sum(static_parts(3, 256, beta)) - sum(static_parts(0, 256, beta))
    richardson = (4 * fine - coarse) / 3
    assert mp.almosteq(
        richardson,
        mp.mpf("-66.97565586470390"),
        rel_eps=mp.mpf("2e-15"),
    )

    eckart = {
        mp.mpf("1.2"): mp.mpf("0.809057716884589"),
        mp.mpf("1.5"): mp.mpf("0.350912351424814"),
        mp.mpf("2.5"): mp.mpf("-0.198393792909241"),
        mp.mpf("3.0"): mp.mpf("-0.342234829135131"),
    }
    for b, expected_value in eckart.items():
        value = eckart_correction(mp.mpf(128), mp.mpf(1), mp.mpf(128), b)
        assert mp.almosteq(value, expected_value, abs_eps=mp.mpf("1e-15"))

    print(
        "PASS Gamma2 Schur, static anharmonic, and Eckart checks; "
        f"old-bound violations={old_violations}"
    )


if __name__ == "__main__":
    main()
