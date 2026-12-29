from math import isclose
from typing import Any

import numpy as np

from uplift_budget import compare, config, evaluate
from uplift_budget.baseline import Rows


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


def fits_with_uplift_scores(s_signs: dict[int, float]) -> tuple[dict[int, Any], Rows]:
    """Fits for every model seed: the S-learner ranks by the true uplift times its seed's sign.

    The conversion model and the T-learner rank by noise, so only the S-learner can win.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    uplift = rng.normal(size=n)
    valid: Rows = {
        "treatment": (rng.random(n) < 0.85).astype(np.int64),
        "conversion": (rng.random(n) < 0.1).astype(np.int64),
    }
    fits = {
        seed: {
            "psi": {"conversion": uplift + 0.1 * rng.normal(size=n)},
            "scores": {
                "random": rng.random(n),
                "conversion_model": rng.random(n),
                "s_learner": s_signs[seed] * uplift,
                "t_learner": rng.random(n),
            },
        }
        for seed in config.MODEL_SEEDS
    }
    return fits, valid


def test_an_uplift_model_replaces_the_conversion_model_only_when_it_clearly_wins() -> None:
    fits, valid = fits_with_uplift_scores({seed: 1.0 for seed in config.MODEL_SEEDS})
    result = compare.decision(fits, valid)
    assert result["s_learner"]["interval_above_zero"]
    assert result["s_learner"]["replaces_conversion_model"]
    assert not result["t_learner"]["interval_above_zero"]
    assert not result["t_learner"]["replaces_conversion_model"]


def test_an_uplift_model_is_not_adopted_when_another_seed_disagrees() -> None:
    signs = {seed: 1.0 for seed in config.MODEL_SEEDS}
    signs[config.MODEL_SEEDS[-1]] = -1.0
    result = compare.decision(*fits_with_uplift_scores(signs))["s_learner"]
    assert result["interval_above_zero"]
    assert not result["other_seeds_agree"]
    assert not result["replaces_conversion_model"]
