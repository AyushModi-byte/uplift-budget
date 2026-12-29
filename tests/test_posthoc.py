from itertools import pairwise
from math import isclose
from typing import Any

import pytest

from uplift_budget import config, posthoc
from uplift_budget.evaluate import ESTIMATORS


def groups() -> list[dict[str, Any]]:
    edges = config.GROUP_EDGES
    return [
        {
            "from": a,
            "to": b,
            **{k: {"estimate": 0.004 / (i + 1), "se": 0.001} for k in ESTIMATORS},
        }
        for i, (a, b) in enumerate(pairwise(edges))
    ]


def test_stopping_later_gains_the_net_value_of_the_groups_in_between() -> None:
    cost = 0.001
    earlier = posthoc.stop_difference(groups(), 0.10, 0.05, cost, "aipw")
    assert isclose(earlier["estimate"], 0.05 * (0.004 / 3 - cost))
    assert isclose(earlier["se"], 0.05 * 0.001)
    later = posthoc.stop_difference(groups(), 0.10, 0.50, cost, "aipw")
    expected = -(0.10 * (0.004 / 4 - cost) + 0.30 * (0.004 / 5 - cost))
    assert isclose(later["estimate"], expected)
    assert isclose(later["se"], ((0.10 * 0.001) ** 2 + (0.30 * 0.001) ** 2) ** 0.5)


def test_stops_must_be_group_edges() -> None:
    with pytest.raises(ValueError):
        posthoc.stop_difference(groups(), 0.10, 0.15, 0.001, "aipw")


def gain_share(estimates: list[float]) -> list[dict[str, Any]]:
    return [
        {"budget": b, **{k: {"estimate": v} for k in ESTIMATORS}}
        for b, v in zip(config.BUDGETS, estimates, strict=True)
    ]


def test_budget_reaching_gives_the_saved_budgets_around_the_target() -> None:
    result = posthoc.budget_reaching(gain_share([0.46, 0.81, 0.9, 0.95, 0.98, 1.0]), 0.8)
    assert result["reached_between"] == [0.01, 0.05]
    assert result["gain_share_at_upper"]["aipw"]["estimate"] == 0.81


def test_budget_reaching_starts_from_zero_when_the_first_budget_suffices() -> None:
    result = posthoc.budget_reaching(gain_share([0.85, 0.9, 0.92, 0.95, 0.98, 1.0]), 0.8)
    assert result["reached_between"] == [0.0, 0.01]
