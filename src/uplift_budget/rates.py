from collections.abc import Sequence
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Any

import duckdb

from uplift_budget.checks import source
from uplift_budget.config import OUTCOMES
from uplift_budget.evaluate import Z95

# One-sided 5% test with 80% power, matching the lower-bound stopping rule.
Z_DETECT = NormalDist().inv_cdf(0.95) + NormalDist().inv_cdf(0.80)


def uplift_se(
    rate_treated: float, rate_control: float, n_treated: float, n_control: float
) -> float:
    """Standard error of a difference between two independent proportions."""
    return sqrt(
        rate_treated * (1 - rate_treated) / n_treated
        + rate_control * (1 - rate_control) / n_control
    )


def arm_rates(con: duckdb.DuckDBPyConnection, path: Path, splits: Sequence[str]) -> dict[str, Any]:
    """Per-arm counts and outcome rates, and the uplift with a 95% interval, for some splits."""
    sums = ", ".join(f"sum({o})" for o in [*OUTCOMES, "exposure"])
    rows = con.execute(
        f"""
        SELECT treatment, count(*), {sums} FROM {source(path)}
        WHERE list_contains(?, split) GROUP BY treatment
        """,
        [list(splits)],
    ).fetchall()
    arms = {
        "treated" if treatment else "control": dict(
            zip(["rows", *OUTCOMES, "exposure"], map(int, counts), strict=True)
        )
        for treatment, *counts in rows
    }
    treated, control = arms["treated"], arms["control"]
    result: dict[str, Any] = {
        "splits": list(splits),
        "rows": treated["rows"] + control["rows"],
        "treated_share": treated["rows"] / (treated["rows"] + control["rows"]),
        "exposure_rate_treated": treated["exposure"] / treated["rows"],
        "arms": arms,
    }
    for outcome in OUTCOMES:
        p_t = treated[outcome] / treated["rows"]
        p_c = control[outcome] / control["rows"]
        se = uplift_se(p_t, p_c, treated["rows"], control["rows"])
        result[outcome] = {
            "rate_treated": p_t,
            "rate_control": p_c,
            "uplift": p_t - p_c,
            "uplift_ci95": [p_t - p_c - Z95 * se, p_t - p_c + Z95 * se],
        }
    return result


def precision_table(
    rates: dict[str, Any], eval_rows: dict[str, int], shares: Sequence[float]
) -> list[dict[str, Any]]:
    """Expected standard error of a group's uplift, for each evaluation set, share and outcome.

    Uses average rates, so it is optimistic for conversion in top-scored groups, where
    rates are higher.
    """
    table = []
    q = rates["treated_share"]
    for eval_set, n in eval_rows.items():
        for share in shares:
            group_rows = n * share
            for outcome in OUTCOMES:
                r = rates[outcome]
                se = uplift_se(
                    r["rate_treated"], r["rate_control"], group_rows * q, group_rows * (1 - q)
                )
                table.append(
                    {
                        "eval_set": eval_set,
                        "share": share,
                        "rows": round(group_rows),
                        "outcome": outcome,
                        "se": se,
                        "detectable_uplift": Z_DETECT * se,
                        "average_uplift_over_se": r["uplift"] / se,
                    }
                )
    return table
