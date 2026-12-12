"""Timing summaries. Median and the type-7 interquartile range."""
import numpy as np

# Fewer than this have no type-7 interquartile range in this paper.
# CONSTANTS.tsv "timed repeats" states the same count.
MIN_SAMPLES = 6


def bootstrap_median(samples, n_boot=10000, seed=20261102):
    x = np.asarray(samples, dtype=np.float64)
    if x.size < 1:
        raise ValueError("empty sample")
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(n_boot, x.size), replace=True)
    meds = np.median(draws, axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "bootstrap_95_low": float(lo),
        "bootstrap_95_high": float(hi),
        "bootstrap_draws": int(n_boot),
        "bootstrap_seed": int(seed),
        "samples": [float(v) for v in x],
    }


def type7_summary(samples):
    """Median and Hyndman-Fan type-7 quartiles.

    At least six samples. Six sorted samples make the median the mean of
    the 3rd and the 4th. A larger count uses the type-7 median,
    h = 1 + (n - 1) / 2.
    """
    x = np.asarray(samples, dtype=np.float64)
    if x.size < MIN_SAMPLES:
        raise ValueError(f"at least six samples are required, got {x.size}")
    order = np.sort(x)
    if x.size == MIN_SAMPLES:
        median = float((order[2] + order[3]) / 2.0)
        if float(np.median(order)) != median:
            raise ValueError("median is not the mean of the 3rd and 4th")
    else:
        median = float(np.quantile(order, 0.5, method="linear"))
    q1, q3 = np.quantile(order, (0.25, 0.75), method="linear")
    return {
        "n": int(x.size),
        "median": median,
        "q1_type7": float(q1),
        "q3_type7": float(q3),
        "iqr": float(q3 - q1),
        "samples": [float(v) for v in x],
        "samples_sorted": [float(v) for v in order],
    }
