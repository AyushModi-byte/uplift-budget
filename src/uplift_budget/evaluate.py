"""Uplift estimates for any set of rows chosen from the features alone.

Every estimate is the mean of a per-row score over the chosen rows, so its standard error
is the standard deviation of those scores over the square root of their count, and a
paired comparison is the mean of row-level differences over the whole evaluation set.
"""

import itertools
from collections.abc import Sequence
from math import sqrt
from statistics import NormalDist
from typing import Any

import numpy as np

Z95 = NormalDist().inv_cdf(0.975)
Z_ONE_SIDED_95 = NormalDist().inv_cdf(0.95)
# The adjusted and the plain estimator, the keys of every estimate below.
ESTIMATORS = ("aipw", "plain")


def aipw_scores(
    y: np.ndarray, t: np.ndarray, e: np.ndarray, mu1: np.ndarray, mu0: np.ndarray
) -> np.ndarray:
    """Doubly robust score: unbiased for a row's uplift if either e or mu1 and mu0 are right.

    The models must be fitted on other rows, so that the scores are independent of them.
    """
    scores = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)
    return np.asarray(scores, dtype=np.float64)


def plain_scores(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Scores whose mean is exactly the difference in means between the arms of these rows.

    Residuals from each arm's mean give the usual two-proportion standard error.
    """
    treated = t == 1
    if treated.all() or not treated.any():
        raise ValueError("Both arms are needed for a difference in means")
    p1, p0, q = y[treated].mean(), y[~treated].mean(), treated.mean()
    residuals = np.where(treated, (y - p1) / q, -(y - p0) / (1 - q))
    return np.asarray(residuals + (p1 - p0), dtype=np.float64)


def summarize(scores: np.ndarray) -> dict[str, Any]:
    mean = float(scores.mean())
    se = float(scores.std(ddof=1) / sqrt(len(scores)))
    return {
        "estimate": mean,
        "se": se,
        "ci95": [mean - Z95 * se, mean + Z95 * se],
        "lower95_one_sided": mean - Z_ONE_SIDED_95 * se,
    }


def ranking(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row indices from highest to lowest score, with ties in a seeded random order."""
    return np.lexsort((rng.random(len(score)), -score))


def tied_rows(score: np.ndarray) -> int:
    """Rows whose score is shared with at least one other row."""
    counts = np.unique(score, return_counts=True)[1]
    return int(counts[counts > 1].sum())


def row_range(n: int, start: float, stop: float) -> slice:
    """Positions in a ranking of n rows that fall between two population shares."""
    return slice(round(start * n), round(stop * n))


def ties_at_cutoff(score: np.ndarray, order: np.ndarray, k: int) -> dict[str, int]:
    """Rows sharing the score of the last row in the top k, and how many of them are inside."""
    tied = score == score[order[k - 1]]
    return {"tied_rows": int(tied.sum()), "tied_inside": int(tied[order[:k]].sum())}


def group_estimate(
    rows: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray
) -> dict[str, Any]:
    treated = int(t[rows].sum())
    plain = plain_scores(y[rows], t[rows])
    return {
        "rows": len(rows),
        "treated": treated,
        "control": len(rows) - treated,
        "rate_treated": float(y[rows][t[rows] == 1].mean()),
        "rate_control": float(y[rows][t[rows] == 0].mean()),
        "aipw": summarize(psi[rows]),
        "plain": summarize(plain),
        "aipw_minus_plain": summarize(psi[rows] - plain),
    }


def budget_contribution(rows: np.ndarray, n: int, scores: np.ndarray) -> np.ndarray:
    """Each of n rows' share of the total of scores over rows, divided by n.

    Scores are centred within rows, so the budget len(rows) / n is treated as fixed. The mean
    is len(rows) / n times the mean of the scores.
    """
    z = np.zeros(n)
    z[rows] = scores - scores.mean()
    return z + len(rows) / n * float(scores.mean())


def gain_rows(rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Row terms whose mean is the gain from contacting rows, per member of the whole population.

    scores holds one score per row of the population. Contacting nobody gains exactly zero.
    """
    if len(rows) == 0:
        return np.zeros(len(scores))
    return budget_contribution(rows, len(scores), scores[rows])


def within_group_plain_scores(
    order: np.ndarray, y: np.ndarray, t: np.ndarray, edges: Sequence[float]
) -> np.ndarray:
    """Each row's plain score, computed within its stopping group of the ranking.

    The mean over any union of groups is each group's difference in means weighted by its
    share of the rows, so groups with different treated shares are never pooled.
    """
    n = len(order)
    scores = np.empty(n)
    for start, stop in itertools.pairwise(edges):
        rows = order[row_range(n, start, stop)]
        scores[rows] = plain_scores(y[rows], t[rows])
    return scores


def plain_decomposition(
    rows: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray, within: np.ndarray
) -> dict[str, Any]:
    """Pooled plain estimate of rows split into a within-group part and a between-group part.

    The between-group part is what pooling adds when the arms' shares differ across groups.
    Each part is a mean of row terms over the same rows, so the split is exact.
    """
    pooled = plain_scores(y[rows], t[rows])
    return {
        "rows": len(rows),
        "pooled": summarize(pooled),
        "within_group": summarize(within[rows]),
        "between_group": summarize(pooled - within[rows]),
        "aipw": summarize(psi[rows]),
        "within_group_minus_aipw": summarize(within[rows] - psi[rows]),
    }


def ratio_of_means(numerator: np.ndarray, denominator: np.ndarray) -> dict[str, Any]:
    """Ratio of two means over the same rows, with a delta-method standard error."""
    r = float(numerator.mean() / denominator.mean())
    return summarize(r + (numerator - r * denominator) / denominator.mean())


def gain_share(rows: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray) -> dict[str, Any]:
    """Share of the total gain from contacting everyone that contacting only rows captures."""
    n = len(y)
    plain = plain_scores(y[rows], t[rows])
    return {
        "aipw": ratio_of_means(budget_contribution(rows, n, psi[rows]), psi),
        "plain": ratio_of_means(budget_contribution(rows, n, plain), plain_scores(y, t)),
    }


def policy_estimates(
    order: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray, edges: Sequence[float]
) -> dict[str, list[dict[str, Any]]]:
    """Estimates for each cumulative budget (top share) and each single stopping group."""
    n = len(order)
    budgets = []
    for stop in edges[1:]:
        rows = order[row_range(n, 0.0, stop)]
        budgets.append(
            {
                "share": stop,
                **group_estimate(rows, y, t, psi),
                "gain_share": gain_share(rows, y, t, psi),
            }
        )
    groups = [
        {"from": start, "to": stop, **group_estimate(order[row_range(n, start, stop)], y, t, psi)}
        for start, stop in itertools.pairwise(edges)
    ]
    return {"budgets": budgets, "groups": groups}


def paired_mean_difference(
    rows_a: np.ndarray, score_a: np.ndarray, rows_b: np.ndarray, score_b: np.ndarray, n: int
) -> dict[str, Any]:
    """Mean of score_a over rows_a minus mean of score_b over rows_b, out of n rows.

    Rows chosen by both largely cancel, so the standard error accounts for the overlap.
    """
    a = budget_contribution(rows_a, n, score_a) * (n / len(rows_a))
    b = budget_contribution(rows_b, n, score_b) * (n / len(rows_b))
    return summarize(np.asarray(a - b, dtype=np.float64))


def paired_difference(
    rows_a: np.ndarray, rows_b: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray
) -> dict[str, Any]:
    """Uplift of rows_a minus uplift of rows_b, two sets from one evaluation set."""
    n = len(y)
    return {
        "aipw": paired_mean_difference(rows_a, psi[rows_a], rows_b, psi[rows_b], n),
        "plain": paired_mean_difference(
            rows_a,
            plain_scores(y[rows_a], t[rows_a]),
            rows_b,
            plain_scores(y[rows_b], t[rows_b]),
            n,
        ),
    }


def qini_rows(
    order: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray, points: int
) -> dict[str, np.ndarray]:
    """Row-level terms whose mean is the Qini coefficient of a ranking.

    The coefficient is the average, over `points` evenly spaced budgets, of the gain from the
    top share minus the gain from the same share chosen at random. Gains are per member of the
    whole population, so contacting everyone gains the average uplift. Being linear in the
    rows, the terms of two rankings can be subtracted for a paired comparison.
    """
    n = len(order)
    plain_all = plain_scores(y, t)
    aipw, plain = np.zeros(n), np.zeros(n)
    for k in range(1, points + 1):
        rows = order[: round(k / points * n)]
        share = len(rows) / n
        aipw += budget_contribution(rows, n, psi[rows]) - share * psi
        plain += budget_contribution(rows, n, plain_scores(y[rows], t[rows])) - share * plain_all
    return {"aipw": aipw / points, "plain": plain / points}
