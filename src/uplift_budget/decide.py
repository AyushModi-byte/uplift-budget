"""Turn the frozen conversion model's ranking into a costed, budgeted contact list.

Run with: uv run python -m uplift_budget.decide

Rows are contacted group by group in ranking order, and a rule stops at the first group that
fails it, or at the budget. The cutoffs are chosen on validation, so the validation net values
are optimistic. The main policy, chosen on validation, is the adjusted point-estimate rule;
the lower-bound rule is its cautious variant. A synthetic check with known true uplift
measures how far each rule falls short of the best possible net value. The test split is
never read.
"""

from typing import Any

import numpy as np

from uplift_budget import baseline, config, data, evaluate, models, record
from uplift_budget.baseline import Rows

# Each rule's group statistic and estimator; the full-budget rule ignores the estimates.
RULES: dict[str, tuple[str, str] | None] = {
    "full_budget": None,
    "point_adjusted": ("estimate", "aipw"),
    "point_plain": ("estimate", "plain"),
    "lower_adjusted": ("lower95_one_sided", "aipw"),
    "lower_plain": ("lower95_one_sided", "plain"),
}
ESTIMATORS = ("aipw", "plain")
CONTRASTS = (
    ("point_adjusted", "point_plain"),
    ("lower_adjusted", "lower_plain"),
    ("lower_adjusted", "point_adjusted"),
)
# Net value differences: the main policy, chosen on validation, against contacting everyone
# up to the budget, and the price of its cautious lower-bound variant.
NET_CONTRASTS = (("point_adjusted", "full_budget"), ("lower_adjusted", "point_adjusted"))


def stop_share(groups: list[dict[str, Any]], rule: str, cost: float, budget: float) -> float:
    """Share of the population contacted before the first group that fails the rule."""
    test = RULES[rule]
    stop = 0.0
    for group in groups:
        if group["to"] > budget:
            break
        if test is not None and group[test[1]][test[0]] <= cost:
            break
        stop = group["to"]
    return stop


def stopping_points(groups: list[dict[str, Any]]) -> list[dict[str, float]]:
    return [
        {
            "budget": budget,
            "cost_ratio": cost,
            **{rule: stop_share(groups, rule, cost, budget) for rule in RULES},
        }
        for budget in config.BUDGETS
        for cost in config.COST_RATIOS
    ]


def disagreements(stops: list[dict[str, float]]) -> dict[str, list[dict[str, float]]]:
    """Budgets and costs at which two rules stop at different groups."""
    return {
        f"{a}_vs_{b}": [
            {"budget": s["budget"], "cost_ratio": s["cost_ratio"], a: s[a], b: s[b]}
            for s in stops
            if s[a] != s[b]
        ]
        for a, b in CONTRASTS
    }


def net_values(
    order: np.ndarray, judges: dict[str, np.ndarray], stops: list[dict[str, float]]
) -> list[dict[str, Any]]:
    """Gain minus contact cost per member of the population, for every rule and cost.

    judges maps each estimator to one score per row. Units are conversion values. Each
    contrast is a paired difference on the same rows.
    """
    n = len(order)
    gains = {
        share: {
            k: evaluate.gain_rows(order[evaluate.row_range(n, 0.0, share)], scores)
            for k, scores in judges.items()
        }
        for share in config.GROUP_EDGES
    }
    table = []
    for s in stops:
        cost = s["cost_ratio"]
        entry: dict[str, Any] = {"budget": s["budget"], "cost_ratio": cost}
        for rule in RULES:
            share = s[rule]
            entry[rule] = {
                "stop": share,
                **{k: evaluate.summarize(gains[share][k] - share * cost) for k in judges},
            }
        for a, b in NET_CONTRASTS:
            entry[f"{a}_minus_{b}"] = {
                k: evaluate.summarize(gains[s[a]][k] - gains[s[b]][k] - (s[a] - s[b]) * cost)
                for k in judges
            }
        table.append(entry)
    return table


def gain_shares(
    order: np.ndarray, y: np.ndarray, t: np.ndarray, judges: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Share of the total gain captured by each budget; the pooled plain share shows its bias."""
    n = len(order)
    shares = []
    for budget in config.BUDGETS:
        rows = order[evaluate.row_range(n, 0.0, budget)]
        shares.append(
            {
                "budget": budget,
                **{
                    k: evaluate.ratio(evaluate.gain_rows(rows, scores), scores)
                    for k, scores in judges.items()
                },
                "plain_pooled": evaluate.gain_share(rows, y, t, judges["aipw"])["plain"],
            }
        )
    return shares


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.asarray(1 / (1 + np.exp(-z)), dtype=np.float64)


def synthetic_rows(n: int, confounding: float, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Rows where feature 0 raises the baseline conversion and, with confounding, the propensity.

    The true uplift depends only on feature 1 and spans the cost grid, as the real groups do;
    the ranking score adds feature 2, so the ranking is imperfect.
    """
    x = rng.normal(size=(n, 3)).astype(np.float32)
    propensity = sigmoid(np.log(0.85 / 0.15) + confounding * x[:, 0])
    t = (rng.random(n) < propensity).astype(np.int64)
    uplift = 0.05 * sigmoid(2.0 * x[:, 1] - 4.0)
    y = (rng.random(n) < sigmoid(-4.0 + 0.6 * x[:, 0]) + t * uplift).astype(np.int64)
    return {
        "features": x,
        "treatment": t,
        "conversion": y,
        "uplift": uplift,
        "score": x[:, 1] + 0.5 * x[:, 2],
    }


def synthetic_replication(seed: int, confounding: float) -> dict[str, Any]:
    """Each rule's shortfall from the best stopping point under the true uplift.

    The best stopping point is chosen among the same group edges, so the shortfall measures
    the estimates, not the ranking.
    """
    rng = np.random.default_rng(seed)
    n = config.SYNTHETIC_ROWS
    train, rows = synthetic_rows(n, confounding, rng), synthetic_rows(n, confounding, rng)
    x, t, y = rows["features"], rows["treatment"], rows["conversion"]
    e = models.propensity(models.fit_classifier(train["features"], train["treatment"], seed), x)
    treated_model, control_model = models.fit_arm_models(
        train["features"], train["treatment"], train["conversion"], seed
    )
    psi = evaluate.aipw_scores(
        y, t, e, models.predict(treated_model, x), models.predict(control_model, x)
    )
    order = evaluate.ranking(rows["score"], rng)
    groups = evaluate.policy_estimates(order, y, t, psi, config.GROUP_EDGES)["groups"]
    true_gain = {
        share: float(rows["uplift"][order[evaluate.row_range(n, 0.0, share)]].sum() / n)
        for share in config.GROUP_EDGES
    }
    shortfalls = []
    for s in stopping_points(groups):
        net = {
            share: gain - share * s["cost_ratio"]
            for share, gain in true_gain.items()
            if share <= s["budget"]
        }
        best = max(net.values())
        shortfalls.append({**s, **{rule: best - net[s[rule]] for rule in RULES}, "best": best})
    group_bias = [
        {
            "from": g["from"],
            "to": g["to"],
            "true": float(rows["uplift"][order[evaluate.row_range(n, g["from"], g["to"])]].mean()),
            **{k: g[k]["estimate"] for k in ESTIMATORS},
        }
        for g in groups
    ]
    return {"shortfalls": shortfalls, "groups": group_bias}


def spread(values: list[float]) -> dict[str, Any]:
    return {
        "mean": float(np.mean(values)),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def synthetic_scenario(confounding: float) -> dict[str, Any]:
    runs = [synthetic_replication(seed, confounding) for seed in config.SYNTHETIC_SEEDS]
    shortfall = {
        rule: [float(np.mean([s[rule] for s in run["shortfalls"]])) for run in runs]
        for rule in RULES
    }
    result: dict[str, Any] = {
        "confounding": confounding,
        "mean_shortfall_over_grid": {rule: spread(v) for rule, v in shortfall.items()},
    }
    for statistic in ("point", "lower"):
        adjusted, plain = f"{statistic}_adjusted", f"{statistic}_plain"
        gaps = [s[adjusted] - s[plain] for run in runs for s in run["shortfalls"]]
        result[f"{adjusted}_minus_{plain}"] = {
            "mean_shortfall_by_seed": spread(
                [a - p for a, p in zip(shortfall[adjusted], shortfall[plain], strict=True)]
            ),
            "cells_adjusted_closer": sum(g < 0 for g in gaps),
            "cells_equal": sum(g == 0 for g in gaps),
            "cells_plain_closer": sum(g > 0 for g in gaps),
        }
    result["group_estimates_mean_over_seeds"] = [
        {key: float(np.mean([run["groups"][i][key] for run in runs])) for key in group}
        for i, group in enumerate(runs[0]["groups"])
    ]
    return result


def synthetic_check() -> dict[str, Any]:
    return {
        "simulated": True,
        "rows_per_split": config.SYNTHETIC_ROWS,
        "seeds": config.SYNTHETIC_SEEDS,
        "scenarios": [synthetic_scenario(c) for c in config.SYNTHETIC_CONFOUNDING],
    }


def run_validation(train: Rows, valid: Rows) -> dict[str, Any]:
    seed = config.MODEL_SEEDS[0]
    fit = baseline.fit_and_score(train, valid, seed)
    order = baseline.policy_orders(fit["scores"], seed)["conversion_model"]
    y, t, psi = valid["conversion"], valid["treatment"], fit["psi"]["conversion"]
    groups = evaluate.policy_estimates(order, y, t, psi, config.GROUP_EDGES)["groups"]
    stops = stopping_points(groups)
    # The plain judge compares arms within each stopping group, because pooling groups whose
    # treated shares differ biases the plain estimate.
    judges = {
        "aipw": psi,
        "plain": evaluate.within_group_plain_scores(order, y, t, config.GROUP_EDGES),
    }
    n = len(y)
    return {
        "policy": "conversion_model",
        "outcome": "conversion",
        "model_seed": seed,
        "validation_rows": n,
        "cost_ratios": config.COST_RATIOS,
        "budgets": config.BUDGETS,
        "groups": groups,
        "stops": stops,
        "disagreements": disagreements(stops),
        "plain_decomposition": [
            {
                "budget": budget,
                **evaluate.plain_decomposition(
                    order[evaluate.row_range(n, 0.0, budget)], y, t, psi, judges["plain"]
                ),
            }
            for budget in config.BUDGETS
        ],
        "gain_share": gain_shares(order, y, t, judges),
        "main_policy": "point_adjusted",
        "net_value_note": "optimistic: the cutoffs were chosen on the same validation rows",
        "net_value": net_values(order, judges, stops),
    }


def main() -> None:
    path = config.FULL_PARQUET
    con = data.connect()
    try:
        train = data.load_rows(con, path, "train")
        valid = data.load_rows(con, path, "validation")
    finally:
        con.close()
    results = {"validation": run_validation(train, valid), "synthetic": synthetic_check()}
    dataset = {"path": path.as_posix(), "source_sha256": config.DATA_SHA256}
    record.write_results("decision", {**record.run_info(), "dataset": dataset, **results})


if __name__ == "__main__":
    main()
