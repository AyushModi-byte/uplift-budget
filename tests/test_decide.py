from itertools import pairwise
from math import isclose
from typing import Any

import numpy as np
import pytest

from uplift_budget import config, decide, evaluate


def group(start: float, stop: float, aipw: float, plain: float, width: float) -> dict[str, Any]:
    """A stopping group whose one-sided lower bound sits `width` below each estimate."""
    return {
        "from": start,
        "to": stop,
        "aipw": {"estimate": aipw, "lower95_one_sided": aipw - width},
        "plain": {"estimate": plain, "lower95_one_sided": plain - width},
    }


GROUPS = [
    group(0.0, 0.1, 0.030, 0.030, 0.010),
    group(0.1, 0.5, 0.008, 0.012, 0.005),
    group(0.5, 1.0, 0.020, 0.020, 0.001),
]


@pytest.mark.parametrize(
    ("rule", "cost", "budget", "expected"),
    [
        ("full_budget", 0.5, 0.5, 0.5),
        ("point_adjusted", 0.010, 1.0, 0.1),
        ("point_plain", 0.010, 1.0, 1.0),
        ("lower_plain", 0.010, 1.0, 0.1),
        ("lower_adjusted", 0.025, 1.0, 0.0),
        ("point_plain", 0.010, 0.1, 0.1),
    ],
)
def test_rules_stop_at_the_first_failing_group_or_the_budget(
    rule: str, cost: float, budget: float, expected: float
) -> None:
    assert decide.stop_share(GROUPS, rule, cost, budget) == expected


def test_a_later_group_that_would_pass_is_never_reached() -> None:
    assert decide.stop_share(GROUPS, "point_adjusted", 0.015, 1.0) == 0.1


def test_disagreements_list_only_the_cells_where_two_rules_stop_apart() -> None:
    stops = [
        {"budget": 1.0, "cost_ratio": 0.01, **{r: 0.1 for r in decide.RULES}},
        {"budget": 1.0, "cost_ratio": 0.02, **{r: 0.1 for r in decide.RULES}, "point_plain": 0.5},
    ]
    result = decide.disagreements(stops)
    assert result["point_adjusted_vs_point_plain"] == [
        {"budget": 1.0, "cost_ratio": 0.02, "point_adjusted": 0.1, "point_plain": 0.5}
    ]
    assert result["lower_adjusted_vs_lower_plain"] == []


def test_net_value_is_the_contacted_share_times_uplift_minus_cost() -> None:
    rng = np.random.default_rng(0)
    n = 10_000
    judges = {"aipw": rng.normal(size=n), "plain": rng.normal(size=n)}
    order = rng.permutation(n)
    cost = 0.05
    stops = [
        {
            "budget": 1.0,
            "cost_ratio": cost,
            **{r: 0.1 for r in decide.RULES},
            "full_budget": 1.0,
            "lower_adjusted": 0.0,
        }
    ]

    entry = decide.net_values(order, judges, stops)[0]

    top = order[:1000]
    for k, scores in judges.items():
        assert isclose(entry["point_adjusted"][k]["estimate"], 0.1 * (scores[top].mean() - cost))
        assert isclose(entry["full_budget"][k]["estimate"], scores.mean() - cost)
    assert entry["lower_adjusted"]["aipw"] == evaluate.summarize(np.zeros(n))
    main = entry["point_adjusted_minus_full_budget"]["aipw"]["estimate"]
    expected = (
        entry["point_adjusted"]["aipw"]["estimate"] - entry["full_budget"]["aipw"]["estimate"]
    )
    assert isclose(main, expected)
    caution = entry["lower_adjusted_minus_point_adjusted"]["aipw"]["estimate"]
    assert isclose(caution, -entry["point_adjusted"]["aipw"]["estimate"])


def test_synthetic_shortfalls_are_never_negative_and_zero_where_a_rule_is_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "SYNTHETIC_ROWS", 50_000)
    result = decide.synthetic_replication(seed=0, confounding=0.2)
    shortfalls = result["shortfalls"]
    assert len(shortfalls) == len(config.BUDGETS) * len(config.COST_RATIOS)
    for s in shortfalls:
        assert all(s[rule] >= 0 for rule in decide.RULES)
    # With a 1% budget and the lowest cost, contacting the first group is best.
    first = next(s for s in shortfalls if s["budget"] == config.BUDGETS[0])
    assert first["full_budget"] == 0


def test_plain_estimate_is_biased_upward_in_the_confounded_synthetic_data() -> None:
    rows = decide.synthetic_rows(400_000, 0.2, np.random.default_rng(0))
    t, y = rows["treatment"], rows["conversion"]
    plain = y[t == 1].mean() - y[t == 0].mean()
    assert plain - rows["uplift"].mean() > 0.001


def falling_groups() -> list[dict[str, Any]]:
    """Groups on the real edges whose uplift falls from 50 to 0.05 per 1,000."""
    estimates = [0.05, 0.01, 0.003, 0.0008, 0.0002, 0.00005]
    edges = config.GROUP_EDGES
    return [group(a, b, u, u, u / 4) for (a, b), u in zip(pairwise(edges), estimates, strict=True)]


def test_stopping_points_cover_the_grid_and_never_exceed_the_budget() -> None:
    stops = decide.stopping_points(falling_groups())
    assert len(stops) == len(config.BUDGETS) * len(config.COST_RATIOS)
    for s in stops:
        assert s["full_budget"] == s["budget"]
        assert all(s[rule] <= s["budget"] for rule in decide.RULES)
        assert s["lower_adjusted"] <= s["point_adjusted"]


def test_a_higher_cost_never_stops_later() -> None:
    stops = decide.stopping_points(falling_groups())
    for budget in config.BUDGETS:
        point = [s["point_adjusted"] for s in stops if s["budget"] == budget]
        assert point == sorted(point, reverse=True)


def test_gain_shares_are_the_budget_times_the_ratio_of_mean_scores() -> None:
    rng = np.random.default_rng(0)
    n = 10_000
    t = (rng.random(n) < 0.85).astype(np.int64)
    y = (rng.random(n) < np.where(t == 1, 0.2, 0.1)).astype(np.int64)
    judges = {"aipw": 0.1 + rng.normal(size=n), "plain": 0.1 + rng.normal(size=n)}
    order = rng.permutation(n)

    shares = decide.gain_shares(order, y, t, judges)

    assert [s["budget"] for s in shares] == list(config.BUDGETS)
    top = order[:1000]
    for k, scores in judges.items():
        expected = 0.1 * scores[top].mean() / scores.mean()
        assert isclose(next(s for s in shares if s["budget"] == 0.1)[k]["estimate"], expected)
        assert isclose(shares[-1][k]["estimate"], 1.0)
    assert isclose(shares[-1]["plain_pooled"]["estimate"], 1.0)
