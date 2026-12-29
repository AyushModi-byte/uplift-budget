from math import isclose
from typing import Any

import numpy as np
import pytest

from uplift_budget import config, decide, final
from uplift_budget.baseline import Rows


def rows(n: int, seed: int) -> Rows:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(config.FEATURES))).astype(np.float32)
    t = (rng.random(n) < 0.85).astype(np.int64)
    p = 1 / (1 + np.exp(-(-3.0 + x[:, 0] + t * (0.5 + x[:, 1]))))
    return {
        "features": x,
        "treatment": t,
        "conversion": (rng.random(n) < p).astype(np.int64),
        "visit": (rng.random(n) < 0.3).astype(np.int64),
    }


@pytest.fixture(scope="module")
def result() -> dict[str, Any]:
    # Stops are given, as the test run reads them from results.json; any valid table will do.
    stops = [
        {"budget": b, "cost_ratio": c, **{r: min(b, 0.2) for r in decide.RULES}}
        for b in config.BUDGETS
        for c in config.COST_RATIOS
    ]
    for s in stops:
        s["full_budget"] = s["budget"]
    return final.evaluate_split(rows(20_000, 0), rows(20_000, 1), stops)


def test_planned_results_come_from_the_named_budget_and_cost(result: dict[str, Any]) -> None:
    plan = final.planned(result)
    main_entry = next(
        e
        for e in result["net_value"]
        if e["budget"] == 1.0 and e["cost_ratio"] == config.MAIN_COST_RATIO
    )
    assert plan["main"]["aipw"] == main_entry["point_adjusted_minus_full_budget"]["aipw"]
    assert plan["main"]["success"] == (plan["main"]["aipw"]["ci95"][0] > 0)
    assert [t["share"] for t in plan["top"]] == list(config.TOP_BUDGETS)
    assert [c["cost_ratio"] for c in plan["price_of_caution"]] == list(config.CAUTION_COST_RATIOS)
    assert plan["gain_share"]["budget"] == config.GAIN_SHARE_BUDGET


def test_within_group_plain_top_uplift_weights_groups_by_size(result: dict[str, Any]) -> None:
    top_10 = final.at_share(result["plain_within_group"], 0.10)["conversion_model"]["estimate"]
    groups = [g for g in result["groups"] if g["to"] <= 0.10]
    weighted = sum(g["plain"]["estimate"] * g["rows"] for g in groups) / sum(
        g["rows"] for g in groups
    )
    assert isclose(top_10, weighted)


def test_max_difference_finds_changed_numbers_and_changed_shape() -> None:
    saved = {"a": [1.0, {"b": 2.0}], "name": "x"}
    assert final.max_difference({"a": [1.0, {"b": 2.0}], "name": "x"}, saved) == 0.0
    assert isclose(final.max_difference({"a": [1.0, {"b": 2.5}], "name": "x"}, saved), 0.5)
    assert final.max_difference({"a": [1.0], "name": "x"}, saved) == float("inf")
    assert final.max_difference({"a": [1.0, {"c": 2.0}], "name": "x"}, saved) == float("inf")
