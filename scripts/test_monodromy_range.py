"""Check both the scalar and coupled propagators at finite and extreme periods."""
import math
import warnings

import numpy as np
import pytest

from algo_det import gelfand_yaglom_log_ratio


@pytest.mark.parametrize("dimension", [1, 2])
def test_constant_curvature_free_normalization(dimension):
    # For -d² + w² the periodic determinant is 4 sinh²(beta*w/2).
    beta = 2.5
    frequency = 0.8
    samples = np.tile(np.eye(dimension) * frequency**2, (32, 1, 1))
    value = gelfand_yaglom_log_ratio(samples, beta, primed=False)
    exact = 2 * dimension * math.log(2 * math.sinh(beta * frequency / 2) / beta)
    assert value["log_ratio"] == pytest.approx(exact, rel=0, abs=1e-8)


@pytest.mark.parametrize("dimension", [1, 2])
def test_long_period_rejected_before_eigendecomposition(dimension):
    samples = np.tile(np.eye(dimension), (32, 1, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        with pytest.raises(np.linalg.LinAlgError, match="nonfinite monodromy"):
            gelfand_yaglom_log_ratio(samples, 4096.0)
