from typing import Any, Callable, cast

import numpy as np
from scipy import stats

import src.config as config


def wilcoxon_test(differences: np.ndarray) -> dict:
    """Test paired differences by the Wilcoxon signed-rank test."""
    differences = differences[~np.isnan(differences)]

    # Treat no difference as no evidence.
    if not np.any(differences != 0):
        return {"statistic": float("nan"), "p_value": 1.0}

    result = cast(Any, stats.wilcoxon(differences))

    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def spearman_test(x: np.ndarray, y: np.ndarray) -> dict:
    """Test the Spearman rank correlation."""
    result = cast(Any, stats.spearmanr(x, y))

    return {"correlation": float(result.statistic), "p_value": float(result.pvalue)}


def adjust_holm(p_values: list[float]) -> list[float]:
    """Adjust p-values by the Holm method."""
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate((len(p_values) - np.arange(len(p_values))) * np.asarray(p_values)[order])
    holm_p_values = np.empty(len(p_values))
    holm_p_values[order] = np.minimum(adjusted, 1.0)

    return holm_p_values.tolist()


def bootstrap_ci(statistic: Callable[[np.ndarray], np.ndarray], sample_count: int) -> tuple[float, float]:
    """Calculate the 95% percentile bootstrap confidence interval by resampling samples."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    resample_indices = rng.integers(0, sample_count, (config.BOOTSTRAP_RESAMPLES, sample_count))
    ci_lower, ci_upper = np.percentile(statistic(resample_indices), [2.5, 97.5])

    return float(ci_lower), float(ci_upper)
