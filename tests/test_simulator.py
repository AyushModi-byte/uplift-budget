from math import isclose
from typing import Any

import pytest

from uplift_budget import config, simulator


def estimate(value: float, half_width: float) -> dict[str, Any]:
    return {"estimate": value, "ci95": [value - half_width, value + half_width]}


def saved_test() -> dict[str, Any]:
    # Net value s * (uplift - r) with an uplift of 5 per 1,000 everywhere, so every stop is known.
    return {
        "rows": 1_000_000,
        "net_value": [
            {
                "budget": b,
                "cost_ratio": c,
                **{
                    rule: {"stop": b, "aipw": estimate(b * (0.005 - c), 0.0001)}
                    for rule in simulator.RULE_LABELS
                },
            }
            for b in config.BUDGETS
            for c in config.COST_RATIOS
        ],
    }


def test_extra_conversions_add_the_contact_cost_back_to_net_value() -> None:
    outcome = simulator.rule_outcome(saved_test(), 0.2, 0.001, "point_adjusted")
    assert outcome["contacts"] == 200_000
    assert isclose(outcome["net_value"][0], 0.2 * 0.004 * 1_000_000)
    assert isclose(outcome["extra_conversions"][0], 0.2 * 0.005 * 1_000_000)
    width = outcome["extra_conversions"][2] - outcome["extra_conversions"][1]
    assert isclose(width, outcome["net_value"][2] - outcome["net_value"][1])


def test_net_value_by_stop_stays_within_the_budget() -> None:
    points = simulator.net_value_by_stop(saved_test(), 0.1, 0.001)
    assert [p["stop"] for p in points] == [0.01, 0.05, 0.1]


def test_unsaved_budget_or_cost_is_an_error() -> None:
    with pytest.raises(KeyError):
        simulator.net_value_entry(saved_test(), 0.3, 0.001)
