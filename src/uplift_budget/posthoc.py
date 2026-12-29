"""Comparisons added after the test run, computed from the saved group estimates only.

They were not in the committed test plan, so they are written to their own section and
the `final` section is left as the test run wrote it. No data is read.
"""

import json
from math import sqrt
from typing import Any

from uplift_budget import config, record
from uplift_budget.evaluate import Z95

SECTION = "added_after_test_run"
STOP = 0.10
OTHER_STOPS = (0.05, 0.20)
ESTIMATORS = ("aipw", "plain")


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


def main() -> None:
    final = json.loads(config.RESULTS_PATH.read_text())["final"]
    section = {
        **record.run_info(),
        "label": "added after the test run, not in the committed test plan",
        "source": "final.validation.groups and final.test.groups; no data read",
        "budget": 1.0,
        "cost_ratio": config.MAIN_COST_RATIO,
        "intervals": "approximate: group standard errors combined as if independent",
        "validation": comparisons(final["validation"]["groups"]),
        "test": comparisons(final["test"]["groups"]),
    }
    record.write_results(SECTION, section)
    for split in ("validation", "test"):
        for c in section[split]:
            cells = "  ".join(
                f"{k}: {c[k]['estimate'] * 1000:.3f} "
                f"({c[k]['ci95'][0] * 1000:.3f} to {c[k]['ci95'][1] * 1000:.3f})"
                for k in ESTIMATORS
            )
            print(f"{split:10s} stop {c['stop']:.0%} minus {c['minus_stop']:.0%}  {cells}")


if __name__ == "__main__":
    main()
