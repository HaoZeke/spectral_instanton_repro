"""Controls for the exact det2 tail formula and sampling ambiguity."""

import math

import numpy as np


def tail_indicator(hs_squared_upper, projected_hs_squared_lower, spectral_gap_lower):
    """Evaluate the analytic bound from independently enclosed operands.

    Floating-point evaluation is an indicator unless the operand and
    arithmetic enclosures have been established separately.
    """
    if not all(map(math.isfinite, (hs_squared_upper, projected_hs_squared_lower, spectral_gap_lower))):
        return math.inf
    if not 0 <= projected_hs_squared_lower <= hs_squared_upper or spectral_gap_lower <= 0:
        return math.inf
    norm = max(1.0, 1.0 / spectral_gap_lower) * math.sqrt(
        hs_squared_upper - projected_hs_squared_lower
    )
    return norm**2 / (2 * (1 - norm)) if norm < 1 else math.inf


def log_abs_determinant(matrix):
    sign, value = np.linalg.slogdet(matrix)
    if sign == 0:
        raise ValueError("singular relative operator")
    return value


def finite_control():
    compressed = np.diag([-1.6, 0.3, -0.2, 0.0, 0.0])
    omitted = np.array([
        [0., 0., 0., 0.01, 0.02],
        [0., 0., 0., -0.02, 0.01],
        [0., 0., 0., 0.01, -0.01],
        [0.01, -0.02, 0.01, 0.04, 0.01],
        [0.02, 0.01, -0.01, 0.01, -0.03],
    ])
    full = compressed + omitted
    identity = np.eye(len(full))
    approximated = log_abs_determinant(identity + compressed) + np.trace(omitted)
    exact = log_abs_determinant(identity + full)
    hs2 = np.sum(full**2)
    projected2 = np.sum(compressed**2)
    gap = np.min(np.abs(np.linalg.eigvalsh(identity + compressed)))
    bound = tail_indicator(hs2, projected2, gap)
    error = abs(exact - approximated)
    assert error <= bound
    assert math.isinf(tail_indicator(1.0, 1.01, 1.0))
    assert math.isinf(tail_indicator(10.0, 0.0, 1.0))
    print(f"Indefinite finite operator: error {error:.9g}; tail formula {bound:.9g}")


def alias_control():
    beta, omega, amplitude, nodes = 160.0, 1.0, 1.0, 256
    epsilon = 2 * math.pi / beta
    r = (1 - epsilon) / (1 + epsilon)
    s = 2 * math.pi * np.arange(nodes) / nodes
    sampled = amplitude * np.sin(nodes * s / 2)**2
    # The Fourier coefficient of g'(s) at n is (-r)^n.
    integral = amplitude * beta / 2 * (1 - (-r)**nodes)
    trace = integral / (2 * omega * math.tanh(beta * omega / 2))
    lower_log_determinant = math.log1p(trace)
    assert np.max(sampled) < 1e-24
    assert lower_log_determinant > 3.7
    print(f"Undetected curvature: max sampled {np.max(sampled):.9g}; "
          f"exact perturbation integral {integral:.9g}; "
          f"analytic log determinant lower bound {lower_log_determinant:.9g}")


if __name__ == "__main__":
    finite_control()
    alias_control()
