"""Results added after the test run, computed from saved estimates only.

They were not in the committed test plan, so they are written to their own section and
the `final` section is left as the test run wrote it. No data is read.
"""

import json
from math import sqrt
from typing import Any

from uplift_budget import config, record
from uplift_budget.evaluate import ESTIMATORS, Z95
from uplift_budget.final import interval

SECTION = "added_after_test_run"
STOP = 0.10
OTHER_STOPS = (0.05, 0.20)
# The brief asks for the budget needed to capture this share of the total gain.
GAIN_TARGET = 0.80


def stop_difference(
    groups: list[dict[str, Any]], stop: float, other: float, cost: float, estimator: str
) -> dict[str, Any]:
    """Net value per member of the population of stopping at `stop` minus stopping at `other`.

    The groups between the two stops are the only rows that differ. Their standard errors are
    combined as if independent, which ignores the small covariance from centring each
    budget's scores, so the interval is approximate.
    """
    low, high = sorted((stop, other))
    between = [g for g in groups if low <= g["from"] and g["to"] <= high]
    if not between or between[0]["from"] != low or between[-1]["to"] != high:
        raise ValueError(f"stops {stop} and {other} are not stopping-group edges")
    sign = 1.0 if other < stop else -1.0
    estimate = sign * sum(
        (g["to"] - g["from"]) * (g[estimator]["estimate"] - cost) for g in between
    )
    se = sqrt(sum(((g["to"] - g["from"]) * g[estimator]["se"]) ** 2 for g in between))
    return {"estimate": estimate, "se": se, "ci95": [estimate - Z95 * se, estimate + Z95 * se]}


def comparisons(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "stop": STOP,
            "minus_stop": other,
            **{
                k: stop_difference(groups, STOP, other, config.MAIN_COST_RATIO, k)
                for k in ESTIMATORS
            },
        }
        for other in OTHER_STOPS
    ]


def budget_reaching(gain_share: list[dict[str, Any]], target: float) -> dict[str, Any]:
    """The two saved budgets between which the adjusted gain share first reaches target.

    Only the saved budgets are known, so the answer is a range on that grid.
    """
    previous = 0.0
    for entry in gain_share:
        if entry["aipw"]["estimate"] >= target:
            return {
                "target": target,
                "reached_between": [previous, entry["budget"]],
                "gain_share_at_upper": {k: entry[k] for k in ESTIMATORS},
            }
        previous = entry["budget"]
    raise ValueError(f"no saved budget reaches a gain share of {target}")


def main() -> None:
    final = json.loads(config.RESULTS_PATH.read_text())["final"]
    section = {
        **record.run_info(),
        "label": "added after the test run, not in the committed test plan",
        "source": "final.validation and final.test, groups and gain_share; no data read",
        "budget": 1.0,
        "cost_ratio": config.MAIN_COST_RATIO,
        "intervals": "approximate: group standard errors combined as if independent",
        "validation": comparisons(final["validation"]["groups"]),
        "test": comparisons(final["test"]["groups"]),
        "budget_reaching_gain_target": {
            split: budget_reaching(final[split]["gain_share"], GAIN_TARGET)
            for split in ("validation", "test")
        },
    }
    record.write_results(SECTION, section)
    for split in ("validation", "test"):
        for c in section[split]:
            cells = "  ".join(f"{k}: {interval(c[k], 1000.0)}" for k in ESTIMATORS)
            print(f"{split:10s} stop {c['stop']:.0%} minus {c['minus_stop']:.0%}  {cells}")
        reach = section["budget_reaching_gain_target"][split]
        low, high = reach["reached_between"]
        share = interval(reach["gain_share_at_upper"]["aipw"], 1.0)
        print(f"{split:10s} {GAIN_TARGET:.0%} of gain reached between {low:.0%} and {high:.0%}")
        print(f"{split:10s} gain share at {high:.0%}: {share}")


if __name__ == "__main__":
    main()
