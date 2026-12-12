"""Thermal ln kappa by quadrature of the exact transmission.

P solves ``-1/2 psi'' + V psi = E psi`` (hbar = m = 1), left-incident,
integrated from ``+R`` to ``-R`` by Dormand-Prince 5(4) in
``net_saddle_ode.c``. Nothing in the computed range is replaced by 1,
and P is not held constant below the lowest node.

The integral is Gauss-Legendre on the panels below. The omitted piece
``(0, emin)`` is bounded by ``emin`` because ``P <= 1``. The omitted
piece ``(U, infinity)`` is bounded by ``exp(-beta U) / beta`` for the
same reason. Both bounds are recorded and are not substituted for a
value of P. A second panel set (twice the splits, 24-point rule
against 16) is the convergence record.

The symmetric Eckart closed form is integrated on the same nodes and
by ``mpmath.quad``. That is the check that the solver and the rule
reproduce a known thermal rate.
"""

import math
import os
import subprocess
import sys
import tempfile

from mpmath import mp, mpf, exp, log, sqrt, pi, sinh, cosh, quad, findroot, diff

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "net_saddle_ode.c")
BINARY = os.path.join(tempfile.gettempdir(), "net_saddle_ode")

RTOL = 1e-15
HEIGHT = 4.0
BETA_C = math.pi / math.sqrt(2.0)
RATIOS = (0.5, 1.0, 4.0 / 3.0, 2.0, 3.0)


def compile_solver():
    subprocess.check_call(
        ["gcc", "-O3", "-std=c11", "-o", BINARY, SOURCE, "-lm"],
        cwd=HERE,
    )


def geomspace(lo, hi, count):
    start = math.log(lo)
    step = (math.log(hi) - start) / (count - 1)
    return [math.exp(start + step * i) for i in range(count)]


def linspace(lo, hi, count):
    step = (hi - lo) / (count - 1)
    return [lo + step * i for i in range(count)]


def edges(splits):
    """Panel edges. ``splits`` doubles the interior density.

    The first edge is low enough that ``emin * 1``, the ``P <= 1`` bound
    on ``(0, emin)``, is negligible next to every thermal integral below.
    """
    low = geomspace(1e-22, 0.25, 12 * splits + 1)
    mid = linspace(0.25, 8.0, 10 * splits + 1)
    high = linspace(8.0, 48.0, 4 * splits + 1)
    out = low + mid[1:] + high[1:]
    for left, right in zip(out, out[1:]):
        if not right > left:
            raise SystemExit("panel edges are not increasing")
    return out


def run_nodes(edge, ngauss):
    header = f"{ngauss} {edge[0]} {edge[-1]} {len(edge)}\n"
    body = "\n".join(f"{value:.17e}" for value in edge)
    proc = subprocess.run(
        [BINARY, "nodes"],
        input=header + body + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    energies, weights = [], []
    for line in proc.stdout.splitlines():
        energy, weight = line.split()
        energies.append(float(energy))
        weights.append(float(weight))
    return energies, weights


def run_transmit(kind, p0, p1, right, energies):
    proc = subprocess.run(
        [BINARY, "transmit", str(kind), repr(p0), repr(p1), repr(right), repr(RTOL)],
        input="\n".join(f"{energy:.17e}" for energy in energies) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    values = [float(line) for line in proc.stdout.splitlines() if line]
    if len(values) != len(energies):
        raise SystemExit(
            f"solver returned {len(values)} values for {len(energies)} energies\n{proc.stderr}"
        )
    return values


def boltzmann_integral(energies, weights, probabilities, beta):
    total = 0.0
    for energy, weight, probability in zip(energies, weights, probabilities):
        total += weight * math.exp(-beta * energy) * probability
    return total


def ln_kappa(beta, height, integral):
    return beta * height + math.log(beta * integral)


def eckart_closed(energy, barrier, width):
    alpha = pi * width * sqrt(2 * barrier)
    wave = 2 * alpha * sqrt(energy / barrier)
    shape = sqrt(4 * alpha * alpha - pi * pi)
    numerator = 2 * sinh(wave / 2) ** 2
    denominator = cosh(wave) + cosh(shape)
    return numerator / denominator


def check_eckart():
    """Pointwise and thermal agreement with the closed form."""
    mp.dps = 40
    barrier = mpf(4)
    width = mpf("0.7")
    right = 16.0
    samples = [
        mpf("1e-16"),
        mpf("1e-8"),
        mpf("0.05"),
        mpf("0.5"),
        mpf(2),
        mpf("3.9"),
        mpf("4.001"),
        mpf(6),
        mpf(12),
    ]
    got = run_transmit(0, 4.0, 0.7, right, [float(energy) for energy in samples])
    worst = 0.0
    for energy, probability in zip(samples, got):
        exact = eckart_closed(energy, barrier, width)
        rel = abs(mpf(probability) / exact - 1)
        worst = max(worst, float(rel))
        print(f"eckart_point E={float(energy)} rel={float(rel):.3e}")
    print(f"eckart_point_max_rel {worst:.6e}")
    if not worst < 1e-12:
        raise SystemExit("Eckart pointwise residual is above 1e-12")

    thermal = 0.0
    for ratio in (0.5, 1.0, 2.0):
        beta = mpf(ratio) * pi / sqrt(2)
        fine_e, fine_w = run_nodes(edges(2), 24)
        probs = run_transmit(0, 4.0, 0.7, right, fine_e)
        integral = boltzmann_integral(fine_e, fine_w, probs, float(beta))
        upper = 48.0
        tail = math.exp(-float(beta) * upper) / float(beta)
        low = fine_e[0]
        # The closed form covers (0, U). The solver starts at emin.
        # low is the P<=1 bound on (0, emin); it is not added as a value.
        closed = quad(lambda energy: exp(-beta * energy) * eckart_closed(energy, barrier, width),
                      [mpf(0), barrier, mpf(upper)])
        got_ln = ln_kappa(float(beta), 4.0, integral + tail)
        exact_ln = float(beta * barrier + log(beta * (closed + exp(-beta * upper) / beta)))
        gap = abs(got_ln - exact_ln)
        thermal = max(thermal, gap)
        room = low + tail
        print(
            f"eckart_thermal b={ratio} gap={gap:.3e} low_bound={low:.3e} tail_bound={tail:.3e}"
        )
        if not gap < 1e-13:
            raise SystemExit("Eckart thermal quadrature is not within 1e-13")
        if not room < 1e-14 * max(integral, 1e-300):
            raise SystemExit("Eckart tail or low-energy bound is not negligible")
    print(f"eckart_thermal_max_abs {thermal:.6e}")


def barrier_rates(name, kind, p0, p1, right):
    coarse_e, coarse_w = run_nodes(edges(1), 16)
    fine_e, fine_w = run_nodes(edges(2), 24)
    coarse_p = run_transmit(kind, p0, p1, right, coarse_e)
    fine_p = run_transmit(kind, p0, p1, right, fine_e)
    rows = []
    for ratio in RATIOS:
        beta = ratio * BETA_C
        coarse = boltzmann_integral(coarse_e, coarse_w, coarse_p, beta)
        fine = boltzmann_integral(fine_e, fine_w, fine_p, beta)
        upper = 48.0
        tail = math.exp(-beta * upper) / beta
        low = fine_e[0]
        if not (low + tail) < 1e-14 * fine:
            raise SystemExit(f"{name} b={ratio} truncation bound is not negligible")
        got = ln_kappa(beta, HEIGHT, fine + tail)
        other = ln_kappa(beta, HEIGHT, coarse + tail)
        refine = abs(got - other)
        rows.append((ratio, got, refine, low, tail))
        print(
            f"{name} b={ratio:.16g} ln={got:.16e} refine={refine:.3e} "
            f"low_bound={low:.3e} tail_bound={tail:.3e}"
        )
    return rows


def axis_value(name, q, above):
    """V(q) below the barrier, V(i q) above it. Both are real."""
    height = mpf(HEIGHT)
    coupling = mpf(0) if name == "gaussian" else mpf("0.15")
    coordinate = q * q
    gaussian = height * exp(coordinate if above else -coordinate)
    return gaussian * (1 + coupling * q**4)


def curvature(name, q):
    """V''(q) on the real axis. At q = 0 this is -8 for both barriers."""
    height = mpf(HEIGHT)
    coupling = mpf(0) if name == "gaussian" else mpf("0.15")
    gauss = height * exp(-q * q)
    return gauss * (
        4 * coupling * q**6
        - 18 * coupling * q**4
        + (4 + 12 * coupling) * q**2
        - 2
    )


def potential(name, q):
    return axis_value(name, q, False)


def turning(name, energy, above):
    height = mpf(HEIGHT)
    if name == "gaussian":
        if above:
            return sqrt(log(energy / height))
        return sqrt(log(height / energy))
    guess = sqrt(log(height / energy)) if not above else sqrt(log(energy / height))
    return findroot(lambda q: axis_value(name, q, above) - energy, guess)


def action(name, energy):
    """Closed-orbit W0. Negative above the barrier (imaginary-axis continuation)."""
    energy = mpf(energy)
    height = mpf(HEIGHT)
    above = energy > height
    qt = turning(name, energy, above)

    def integrand(s):
        q = qt * (1 - s * s)
        if above:
            gap = energy - axis_value(name, q, True)
        else:
            gap = axis_value(name, q, False) - energy
        # The integrand is zero at the turning point. A negative gap there
        # is the root residual, not a complex continuation.
        if not gap > 0:
            return mpf(0)
        return 8 * qt * s * sqrt(2 * gap)

    value = quad(integrand, [0, 1])
    return -as_real(value, f"{name} W0") if above else as_real(value, f"{name} W0")


def action_slope(name, energy):
    """dW0/dE below the barrier. The turning-point boundary term vanishes."""
    energy = mpf(energy)
    qt = turning(name, energy, False)

    def integrand(s):
        q = qt * (1 - s * s)
        gap = potential(name, q) - energy
        if not gap > 0:
            return mpf(0)
        return -8 * qt * s / sqrt(2 * gap)

    return as_real(quad(integrand, [0, 1]), f"{name} W0 slope")


def as_real(value, what):
    if abs(mp.im(value)) > mpf("1e-18") * (1 + abs(value)):
        raise SystemExit(f"{what} is not real: {value}")
    return mp.re(value)


def _binom(n, k):
    if k < 0 or k > n:
        return 0
    value = 1
    for i in range(k):
        value = value * (n - i) // (i + 1)
    return value


class _Jet:
    """Raw energy derivatives `[f, f', f'', f''', f'''']`."""

    def __init__(self, coeffs):
        self.c = [mpf(coeff) for coeff in coeffs]
        if len(self.c) != 5:
            raise SystemExit("an energy jet must carry five derivatives")

    @staticmethod
    def const(value):
        return _Jet([value, 0, 0, 0, 0])

    def __add__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet.const(other)
        return _Jet([self.c[i] + other.c[i] for i in range(5)])

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet.const(other)
        return _Jet([self.c[i] - other.c[i] for i in range(5)])

    def __mul__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet.const(other)
        out = [mpf(0)] * 5
        for n in range(5):
            total = mpf(0)
            for k in range(n + 1):
                total += _binom(n, k) * self.c[k] * other.c[n - k]
            out[n] = total
        return _Jet(out)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        if not isinstance(other, _Jet):
            other = _Jet.const(other)
        if other.c[0] == 0:
            raise SystemExit("an energy jet was divided by zero")
        out = [mpf(0)] * 5
        for n in range(5):
            total = self.c[n]
            for k in range(n):
                total -= _binom(n, k) * out[k] * other.c[n - k]
            out[n] = total / other.c[0]
        return _Jet(out)


def _jet_sqrt(value):
    if not value.c[0] > 0:
        raise SystemExit("an energy square root left the positive reals")
    out = [sqrt(value.c[0]), mpf(0), mpf(0), mpf(0), mpf(0)]
    for n in range(1, 5):
        total = value.c[n]
        for k in range(1, n):
            total -= _binom(n, k) * out[k] * out[n - k]
        out[n] = total / (2 * out[0])
    return _Jet(out)


def _jet_exp(value):
    out = [exp(value.c[0])]
    for n in range(1, 5):
        total = mpf(0)
        for k in range(n):
            total += _binom(n - 1, k) * out[k] * value.c[n - k]
        out.append(total)
    return _Jet(out)


def _jet_ln(value):
    if not value.c[0] > 0:
        raise SystemExit("an energy logarithm left the positive reals")
    out = [log(value.c[0]), mpf(0), mpf(0), mpf(0), mpf(0)]
    for n in range(1, 5):
        total = value.c[n]
        for k in range(n - 1):
            total -= _binom(n - 1, k) * out[k + 1] * value.c[n - 1 - k]
        out[n] = total / value.c[0]
    return _Jet(out)


def _jet_f(value):
    """`(exp(z) - 1) / z`, with value 1 at `z = 0`.

    The power series is `Σ z^n / (n+1)!`. It is entire, so the removable
    point needs no finite-difference quotient.
    """
    acc = _Jet.const(1)
    term = _Jet.const(1)
    for n in range(1, 160):
        term = term * value / (n + 1)
        acc = acc + term
        scale = 1 + max(abs(acc.c[i]) for i in range(5))
        if all(abs(term.c[i]) <= mpf("1e-30") * scale for i in range(5)):
            return acc
    raise SystemExit("the gaussian (exp(z)-1)/z series did not converge")


def gaussian_w0_derivatives(energy):
    """Derivatives 0..4 of the Gaussian closed orbit at `energy`.

    `V = H exp(-q²)` and `q_t = sqrt(ln(H/E))`. On `q = q_t (1 - s²)` the
    orbit integral has fixed limits `s ∈ [0, 1]`. With `α = ln(H/E)` and
    `f(z) = (exp(z) - 1) / z`, the integrand is

    `8 α sqrt(2 E) s² sqrt((2 - s²) f(α s² (2 - s²)))`.

    Every factor is analytic for `E ∈ (0, H)`. The derivatives are integrals
    of those exact derivatives. They are not an `mp.diff` of the integral.
    """
    saved = mp.dps
    mp.dps = max(saved, 40)
    try:
        energy = mpf(energy)
        height = mpf(HEIGHT)
        if not (mpf(0) < energy < height):
            raise SystemExit("gaussian derivatives are for an energy under the barrier")
        e_jet = _Jet([energy, 1, 0, 0, 0])
        alpha = _Jet.const(log(height)) - _jet_ln(e_jet)
        sqrt_e = _jet_sqrt(e_jet)
        scale = _Jet.const(8 * sqrt(2))

        def integrand(s):
            s = mpf(s)
            width = s * s * (2 - s * s)
            reduced = _jet_f(alpha * width)
            body = alpha * sqrt_e * (s * s) * _jet_sqrt(_Jet.const(2 - s * s) * reduced)
            return scale * body

        return [quad(lambda s, order=order: integrand(s).c[order], [0, 1]) for order in range(5)]
    finally:
        mp.dps = saved


def kemble_and_rpi(name):
    """Kemble by direct quadrature of `1/(1+exp(W0))`, and RPI at the saddle.

    The Gaussian `W''''` is `gaussian_w0_derivatives`. The quartic turning
    point is a root, so that barrier still differentiates the orbit with
    `mp.diff`.
    """
    mp.dps = 25
    for q in (mpf(0), mpf("0.4"), mpf("1.2")):
        got = curvature(name, q)
        ref = diff(lambda point: potential(name, point), q, 2)
        if abs(got - ref) > mpf("1e-18") * (1 + abs(ref)):
            raise SystemExit(f"{name} curvature disagrees with mp.diff at {q}")
    height = mpf(HEIGHT)
    beta_c = pi / sqrt(2)
    low = mpf("1e-12")

    def kemble_integral(beta, breaks):
        def integrand(energy):
            w0 = action(name, energy)
            return exp(-beta * energy) / (1 + exp(w0))

        return quad(integrand, breaks)

    for ratio in RATIOS:
        beta = mpf(ratio) * beta_c
        upper = mpf(80)
        integral = kemble_integral(beta, [low, height, upper])
        integral_fine = kemble_integral(beta, [low, mpf("0.2"), height, mpf(8), upper])
        tail = exp(-beta * upper) / beta
        got = beta * height + log(beta * integral)
        other = beta * height + log(beta * integral_fine)
        got = as_real(got, f"{name} kemble")
        other = as_real(other, f"{name} kemble split")
        print(
            f"{name}_kemble b={ratio:.16g} ln={float(got):.16e} "
            f"refine={float(abs(got - other)):.3e} "
            f"low_bound={float(low):.3e} tail_bound={float(tail):.3e}"
        )
        if ratio <= 1:
            print(f"{name}_rpi b={ratio:.16g} refused")
            continue

        def period(energy):
            return -action_slope(name, mp.re(energy))

        lo = mpf("0.05")
        hi = height * (1 - mpf("1e-6"))
        if not (period(lo) > beta > period(hi)):
            raise SystemExit(f"{name} b={ratio} has no instanton bracket")
        saddle = findroot(lambda energy: period(energy) - beta, (lo, hi), solver="anderson")
        saddle = as_real(saddle, f"{name} saddle")
        if name == "gaussian":
            derivatives = gaussian_w0_derivatives(saddle)
            direct = action(name, saddle)
            # The factored integrand is the closed orbit. `action_slope` is a
            # second quadrature and is not this derivative.
            if abs(derivatives[0] - direct) > mpf("1e-16") * (1 + abs(direct)):
                raise SystemExit(
                    f"gaussian analytic W0 {derivatives[0]} disagrees with the orbit {direct}"
                )
        else:
            derivatives = [
                as_real(
                    diff(lambda point: action(name, point), saddle, n),
                    f"{name} W0 derivative {n}",
                )
                for n in range(5)
            ]
        w0, _first, second, third, fourth = derivatives

        def eye(energy):
            qt = turning(name, energy, False)

            def integrand(s):
                q = qt * (1 - s * s)
                gap = potential(name, q) - energy
                if not gap > 0:
                    return mpf(0)
                return 8 * qt * s * curvature(name, q) / sqrt(2 * gap)

            return as_real(quad(integrand, [0, 1]), f"{name} curvature integral")

        w2 = as_real(diff(eye, saddle) / 24, f"{name} W2")
        gamma1 = -w2 - fourth / (8 * second**2) + 5 * third**2 / (24 * second**3)
        gamma1 = as_real(gamma1, f"{name} gamma1")
        leading = beta * height - beta * saddle - w0 + log(beta * sqrt(2 * pi / abs(second)))
        leading = as_real(leading, f"{name} leading")
        print(
            f"{name}_rpi b={ratio:.16g} leading={float(leading):.16e} "
            f"gamma1={float(gamma1):.16e} lin={float(leading + log(1 + gamma1)):.16e} "
            f"cum={float(leading + gamma1):.16e} fourth={float(fourth):.16e}"
        )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "exact"
    if mode not in ("exact", "compare", "columns"):
        raise SystemExit("usage: net_saddle_exact.py [exact|compare|columns]")
    if mode in ("exact", "compare"):
        compile_solver()
        check_eckart()
        barrier_rates("gaussian", 1, HEIGHT, 0.0, 12.0)
        barrier_rates("quartic", 2, HEIGHT, 0.15, 12.0)
    if mode in ("compare", "columns"):
        kemble_and_rpi("gaussian")
        kemble_and_rpi("quartic")


if __name__ == "__main__":
    main()
