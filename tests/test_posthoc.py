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
