"""Compare the S-learner and T-learner with the conversion model on validation.

Run with: uv run python -m uplift_budget.compare

Every policy ranks by a conversion model and is evaluated on both outcomes, so visit shows
what the conversion decision does to the secondary outcome. The test split is never read.
"""

from typing import Any

import numpy as np

from uplift_budget import baseline, config, data, evaluate, models, record
from uplift_budget.baseline import Rows

UPLIFT_MODELS = ("s_learner", "t_learner")
PAIRS = [("conversion_model", "random")] + [(m, "conversion_model") for m in UPLIFT_MODELS]


def fit_and_score(train: Rows, valid: Rows, seed: int) -> dict[str, Any]:
    """The baseline fit, plus the S-learner and T-learner scores for conversion."""
    fit = baseline.fit_and_score(train, valid, seed)
    s_model = models.fit_s_learner(train["features"], train["treatment"], train["conversion"], seed)
    fit["best_iterations"]["s_learner"] = s_model.best_iteration
    fit["scores"]["s_learner"] = models.s_learner_uplift(s_model, valid["features"])
    # The T-learner reuses the per-arm conversion models of the AIPW score.
    mu1, mu0 = fit["mu"]["conversion"]
    fit["scores"]["t_learner"] = mu1 - mu0
    return fit


def qini_results(
    orders: dict[str, np.ndarray], y: np.ndarray, t: np.ndarray, psi: np.ndarray
) -> dict[str, Any]:
    terms = {
        name: evaluate.qini_rows(order, y, t, psi, config.QINI_POINTS)
        for name, order in orders.items()
    }
    return {
        "points": config.QINI_POINTS,
        "policies": {
            name: {kind: evaluate.summarize(v) for kind, v in rows.items()}
            for name, rows in terms.items()
        },
        **{
            f"{a}_minus_{b}": {
                kind: evaluate.summarize(terms[a][kind] - terms[b][kind])
                for kind in ("aipw", "plain")
            }
            for a, b in PAIRS
        },
    }


def decision(fits: dict[int, dict[str, Any]], valid: Rows) -> dict[str, Any]:
    """The rule fixed before any uplift model was run, applied to each uplift model."""
    y, t = valid["conversion"], valid["treatment"]
    k = round(config.DECISION_BUDGET * len(y))
    main_seed = config.MODEL_SEEDS[0]
    result: dict[str, Any] = {"budget": config.DECISION_BUDGET, "outcome": "conversion"}
    for model in UPLIFT_MODELS:
        by_seed = {}
        for seed, fit in fits.items():
            orders = baseline.policy_orders(fit["scores"], seed)
            by_seed[seed] = evaluate.paired_difference(
                orders[model][:k], orders["conversion_model"][:k], y, t, fit["psi"]["conversion"]
            )["aipw"]
        main = by_seed[main_seed]
        others_agree = all(by_seed[s]["estimate"] > 0 for s in by_seed if s != main_seed)
        result[model] = {
            "minus_conversion_model_by_seed": by_seed,
            "interval_above_zero": main["ci95"][0] > 0,
            "other_seeds_agree": others_agree,
            "replaces_conversion_model": main["ci95"][0] > 0 and others_agree,
        }
    return result


def overlap(
    orders: dict[str, np.ndarray], valid: Rows, psi: dict[str, np.ndarray], a: str, b: str
) -> dict[str, Any]:
    """How many rows two policies' top budgets share, and the uplift of the rows only one picks.

    Both budgets have the same size, so the gap between the two budgets' estimates is the
    share of rows that differ times the gap between the two exclusive sets.
    """
    t = valid["treatment"]
    k = round(config.DECISION_BUDGET * len(t))
    top_a, top_b = orders[a][:k], orders[b][:k]
    only_a, only_b = np.setdiff1d(top_a, top_b), np.setdiff1d(top_b, top_a)
    result: dict[str, Any] = {
        "budget": config.DECISION_BUDGET,
        "rows": k,
        "shared_rows": k - len(only_a),
        "shared_share": (k - len(only_a)) / k,
    }
    for outcome in config.OUTCOMES:
        y = valid[outcome]
        result[outcome] = {
            f"only_{a}": evaluate.group_estimate(only_a, y, t, psi[outcome]),
            f"only_{b}": evaluate.group_estimate(only_b, y, t, psi[outcome]),
            f"only_{a}_minus_only_{b}": evaluate.paired_difference(
                only_a, only_b, y, t, psi[outcome]
            ),
        }
    return result


def ties(fit: dict[str, Any], orders: dict[str, np.ndarray]) -> dict[str, Any]:
    n = len(fit["e"])
    return {
        name: {
            "tied_rows": evaluate.tied_rows(score),
            "at_cutoffs": [
                {"share": share, **evaluate.ties_at_cutoff(score, orders[name], round(share * n))}
                for share in config.GROUP_EDGES[1:]
            ],
        }
        for name, score in fit["scores"].items()
    }


def sensitivity(fits: dict[int, dict[str, Any]], valid: Rows) -> dict[str, Any]:
    """Budget estimates over tie orders for the uplift models, and over model seeds for all."""
    fit, t = fits[config.MODEL_SEEDS[0]], valid["treatment"]
    result: dict[str, Any] = {"tie_orders": {}, "model_seeds": {}}
    for outcome in config.OUTCOMES:
        y, psi = valid[outcome], fit["psi"][outcome]
        result["tie_orders"][outcome] = {
            model: baseline.spread_by_budget(
                [
                    baseline.budget_estimates(
                        evaluate.ranking(fit["scores"][model], np.random.default_rng(s)),
                        y,
                        t,
                        psi,
                    )
                    for s in range(config.TIE_ORDERS)
                ]
            )
            for model in UPLIFT_MODELS
        }
        result["model_seeds"][outcome] = {
            policy: baseline.spread_by_budget(
                [
                    baseline.budget_estimates(
                        baseline.policy_orders(f["scores"], seed)[policy], y, t, f["psi"][outcome]
                    )
                    for seed, f in fits.items()
                ]
            )
            for policy in fit["scores"]
        }
    return result


def run_comparison(train: Rows, valid: Rows) -> dict[str, Any]:
    fits = {seed: fit_and_score(train, valid, seed) for seed in config.MODEL_SEEDS}
    main_seed = config.MODEL_SEEDS[0]
    fit, t = fits[main_seed], valid["treatment"]
    orders = baseline.policy_orders(fit["scores"], main_seed)
    return {
        "model_seeds": config.MODEL_SEEDS,
        "main_seed": main_seed,
        "train_rows": len(train["treatment"]),
        "validation_rows": len(t),
        "model_params": config.MODEL_PARAMS,
        "best_iterations": {seed: f["best_iterations"] for seed, f in fits.items()},
        "decision": decision(fits, valid),
        "top_overlap": overlap(orders, valid, fit["psi"], "s_learner", "conversion_model"),
        "ties": ties(fit, orders),
        "outcomes": {
            outcome: {
                **baseline.outcome_results(orders, valid[outcome], t, fit["psi"][outcome], PAIRS),
                "qini": qini_results(orders, valid[outcome], t, fit["psi"][outcome]),
            }
            for outcome in config.OUTCOMES
        },
        "sensitivity": sensitivity(fits, valid),
    }


def main() -> None:
    path = config.FULL_PARQUET
    con = data.connect()
    try:
        train = data.load_rows(con, path, "train")
        valid = data.load_rows(con, path, "validation")
    finally:
        con.close()
    results = run_comparison(train, valid)
    dataset = {"path": path.as_posix(), "source_sha256": config.DATA_SHA256}
    record.write_results("uplift_models", {**record.run_info(), "dataset": dataset, **results})


if __name__ == "__main__":
    main()
