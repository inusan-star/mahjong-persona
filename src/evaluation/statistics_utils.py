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


def partial_spearman_test(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> dict:
    """Test the Spearman partial rank correlation."""
    ranks = stats.rankdata(np.column_stack([x, y, covariates]), axis=0)

    # Correlate the residuals after regressing on the covariates.
    design = np.column_stack([np.ones(len(ranks)), ranks[:, 2:]])
    residuals = ranks[:, :2] - design @ np.linalg.lstsq(design, ranks[:, :2], rcond=None)[0]
    correlation = float(np.corrcoef(residuals, rowvar=False)[0, 1])

    # Reduce the degrees of freedom by the covariates.
    dof = len(ranks) - 2 - covariates.shape[1]
    t_statistic = correlation * np.sqrt(dof / (1 - correlation**2))

    return {"correlation": correlation, "p_value": float(2 * stats.t.sf(abs(t_statistic), dof))}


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


def split_half_statistics(group_codes: np.ndarray, values: np.ndarray, statistic: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Calculate the statistics of each group on both halves of random splits of its samples."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    group_count = int(group_codes.max()) + 1
    columns = np.ascontiguousarray(values.T, dtype=float)
    halves = []

    for _ in range(config.SPLIT_HALF_ITERATIONS):
        # Sum the values of each group in each half.
        half_codes = group_codes + group_count * (rng.random(len(group_codes)) < 0.5)
        sums = np.stack([np.bincount(half_codes, weights=column, minlength=2 * group_count) for column in columns], axis=-1)
        halves.append([statistic(half_sums) for half_sums in sums.reshape(2, group_count, -1)])

    return np.array(halves)


def split_half_reliability(halves: np.ndarray) -> np.ndarray:
    """Average the Spearman-Brown corrected rank correlations between halves over random splits."""
    ranks = stats.rankdata(halves, axis=2)
    ranks -= ranks.mean(axis=2, keepdims=True)
    correlations = (ranks[:, 0] * ranks[:, 1]).sum(axis=1) / np.sqrt((ranks[:, 0] ** 2).sum(axis=1) * (ranks[:, 1] ** 2).sum(axis=1))

    return (2 * correlations / (1 + correlations)).mean(axis=0)
