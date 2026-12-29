from math import isclose

import numpy as np

from uplift_budget import compare, evaluate


def test_overlap_splits_the_gap_between_two_budgets_into_the_rows_that_differ() -> None:
    rng = np.random.default_rng(0)
    n = 10_000
    t = (rng.random(n) < 0.85).astype(np.int64)
    valid = {
        "treatment": t,
        "conversion": (rng.random(n) < 0.1).astype(np.int64),
        "visit": (rng.random(n) < 0.3).astype(np.int64),
    }
    psi = {outcome: rng.normal(size=n) for outcome in ("conversion", "visit")}
    score = rng.random(n)
    orders = {
        "a": evaluate.ranking(score, rng),
        "b": evaluate.ranking(score + 0.3 * rng.random(n), rng),
    }

    result = compare.overlap(orders, valid, psi, "a", "b")

    k = result["rows"]
    assert k == 1000
    assert result["shared_rows"] == len(np.intersect1d(orders["a"][:k], orders["b"][:k]))
    budget_gap = (
        psi["conversion"][orders["a"][:k]].mean() - psi["conversion"][orders["b"][:k]].mean()
    )
    exclusive_gap = result["conversion"]["only_a_minus_only_b"]["aipw"]["estimate"]
    assert isclose(budget_gap, (1 - result["shared_share"]) * exclusive_gap, rel_tol=1e-9)
