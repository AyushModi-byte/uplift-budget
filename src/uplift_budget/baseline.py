"""Fit the propensity and outcome models on train, evaluate the baselines on validation.

Run with: uv run python -m uplift_budget.baseline

The test split is never read. The main results use the first model seed; the sensitivity
section repeats the budget estimates over model seeds, tie orders, and validation rows whose
features never appear in train.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from uplift_budget import config, data, evaluate, models, record
from uplift_budget.rates import Z_DETECT

Rows = dict[str, np.ndarray]


def fit_and_score(train: Rows, valid: Rows, seed: int) -> dict[str, Any]:
    """Fit every model on train with one seed; return the validation scores they give."""
    x, t = valid["features"], valid["treatment"]
    propensity_model = models.fit_classifier(train["features"], train["treatment"], seed)
    e = models.propensity(propensity_model, x)
    fit: dict[str, Any] = {
        "e": e,
        "psi": {},
        "mu": {},
        "best_iterations": {"propensity": propensity_model.best_iteration},
    }
    for outcome in config.OUTCOMES:
        treated_model, control_model = models.fit_arm_models(
            train["features"], train["treatment"], train[outcome], seed
        )
        mu1, mu0 = models.predict(treated_model, x), models.predict(control_model, x)
        fit["mu"][outcome] = (mu1, mu0)
        fit["psi"][outcome] = evaluate.aipw_scores(valid[outcome], t, e, mu1, mu0)
        fit["best_iterations"][f"{outcome}_treated"] = treated_model.best_iteration
        fit["best_iterations"][f"{outcome}_control"] = control_model.best_iteration
    # The conversion baseline is the treated-arm conversion model itself.
    fit["scores"] = {
        # A stream separate from the one policy_orders uses to break ties.
        "random": np.random.default_rng([seed, 1]).random(len(t)),
        "conversion_model": fit["mu"]["conversion"][0],
    }
    return fit


def policy_orders(scores: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: evaluate.ranking(score, rng) for name, score in scores.items()}


def budget_estimates(
    order: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray
) -> list[dict[str, float]]:
    """AIPW and plain uplift at each cumulative budget, without intervals."""
    estimates = []
    for share in config.GROUP_EDGES[1:]:
        g = evaluate.group_estimate(order[evaluate.row_range(len(order), 0.0, share)], y, t, psi)
        estimates.append(
            {"share": share, "aipw": g["aipw"]["estimate"], "plain": g["plain"]["estimate"]}
        )
    return estimates


def spread_by_budget(runs: list[list[dict[str, float]]]) -> list[dict[str, Any]]:
    """Mean, minimum and maximum of each budget's estimates over several runs."""

    def spread(values: list[float]) -> dict[str, float]:
        return {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}

    return [
        {
            "share": budgets[0]["share"],
            "aipw": spread([b["aipw"] for b in budgets]),
            "plain": spread([b["plain"] for b in budgets]),
        }
        for budgets in zip(*runs, strict=True)
    ]


def precision(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Measured standard error of each stopping group, and the uplift it could detect."""
    return [
        {
            "from": g["from"],
            "to": g["to"],
            "rows": g["rows"],
            "rate_treated": g["rate_treated"],
            "rate_control": g["rate_control"],
            "se_plain": g["plain"]["se"],
            "se_aipw": g["aipw"]["se"],
            "detectable_uplift_plain": Z_DETECT * g["plain"]["se"],
            "detectable_uplift_aipw": Z_DETECT * g["aipw"]["se"],
        }
        for g in groups
    ]


def outcome_results(
    orders: dict[str, np.ndarray],
    y: np.ndarray,
    t: np.ndarray,
    psi: np.ndarray,
    pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Estimates for every policy, and paired differences at each budget for each pair."""
    n = len(y)
    policies = {
        name: evaluate.policy_estimates(order, y, t, psi, config.GROUP_EDGES)
        for name, order in orders.items()
    }
    differences: dict[str, list[dict[str, Any]]] = {f"{a}_minus_{b}": [] for a, b in pairs}
    for share in config.GROUP_EDGES[1:]:
        rows = {name: order[evaluate.row_range(n, 0.0, share)] for name, order in orders.items()}
        for a, b in pairs:
            differences[f"{a}_minus_{b}"].append(
                {"share": share, **evaluate.paired_difference(rows[a], rows[b], y, t, psi)}
            )
    return {
        "all_rows": evaluate.group_estimate(np.arange(n), y, t, psi),
        "policies": policies,
        **differences,
        "precision_conversion_model_groups": precision(policies["conversion_model"]["groups"]),
    }


def group_diagnostics(
    rows: np.ndarray, y: np.ndarray, t: np.ndarray, fit: dict[str, Any], outcome: str
) -> dict[str, Any]:
    """Why the AIPW and plain estimates of one group differ: propensity, models, largest scores.

    The AIPW estimate is the model term mean(mu1 - mu0) plus the treated residual term
    mean(T (Y - mu1) / e) minus the control residual term mean((1 - T)(Y - mu0) / (1 - e)).
    """
    e, psi = fit["e"][rows], fit["psi"][outcome][rows]
    mu1, mu0 = (m[rows] for m in fit["mu"][outcome])
    yr, treated = y[rows], t[rows] == 1
    largest = np.argsort(-np.abs(psi))[:5]
    return {
        "rows": len(rows),
        "propensity": {
            "min": float(e.min()),
            "p01": float(np.quantile(e, 0.01)),
            "p50": float(np.median(e)),
            "p99": float(np.quantile(e, 0.99)),
            "max": float(e.max()),
            "mean_treated": float(e[treated].mean()),
            "mean_control": float(e[~treated].mean()),
        },
        "mu0_mean_treated": float(mu0[treated].mean()),
        "mu0_mean_control": float(mu0[~treated].mean()),
        "mu1_mean_treated": float(mu1[treated].mean()),
        "mu1_mean_control": float(mu1[~treated].mean()),
        "model_term": float((mu1 - mu0).mean()),
        "treated_residual_term": float((treated * (yr - mu1) / e).mean()),
        "control_residual_term": float((~treated * (yr - mu0) / (1 - e)).mean()),
        "largest_abs_scores": [
            {
                "score": float(psi[i]),
                "treatment": int(treated[i]),
                "y": int(yr[i]),
                "e": float(e[i]),
            }
            for i in largest
        ],
        "largest_five_share_of_score_sum": float(psi[largest].sum() / psi.sum()),
    }


def seen_split(
    rows: np.ndarray, seen: np.ndarray, y: np.ndarray, t: np.ndarray, psi: np.ndarray
) -> dict[str, Any]:
    """Uplift of the rows whose features appear in train, of the others, and the difference."""
    rows_seen, rows_unseen = rows[seen[rows]], rows[~seen[rows]]
    return {
        "seen": evaluate.group_estimate(rows_seen, y, t, psi),
        "unseen": evaluate.group_estimate(rows_unseen, y, t, psi),
        "seen_minus_unseen": evaluate.paired_difference(rows_seen, rows_unseen, y, t, psi),
    }


def sensitivity(fits: dict[int, dict[str, Any]], valid: Rows, seen: np.ndarray) -> dict[str, Any]:
    main_seed = config.MODEL_SEEDS[0]
    fit, t, n = fits[main_seed], valid["treatment"], len(valid["treatment"])
    score = fit["scores"]["conversion_model"]
    order = policy_orders(fit["scores"], main_seed)["conversion_model"]
    unseen = np.flatnonzero(~seen)
    unseen_order = evaluate.ranking(score[unseen], np.random.default_rng(main_seed))

    result: dict[str, Any] = {
        "cutoff_ties": [
            {"share": share, **evaluate.ties_at_cutoff(score, order, round(share * n))}
            for share in config.GROUP_EDGES[1:]
        ],
        "validation_rows_seen_in_train": int(seen.sum()),
        "tie_orders": {},
        "model_seeds": {},
        "unseen_in_train": {},
        "seen_in_train_split": {},
    }
    tie_orders = [
        evaluate.ranking(score, np.random.default_rng(s)) for s in range(config.TIE_ORDERS)
    ]
    for outcome in config.OUTCOMES:
        y, psi = valid[outcome], fit["psi"][outcome]
        result["tie_orders"][outcome] = spread_by_budget(
            [budget_estimates(o, y, t, psi) for o in tie_orders]
        )
        result["model_seeds"][outcome] = {
            policy: spread_by_budget(
                [
                    budget_estimates(
                        policy_orders(f["scores"], seed)[policy], y, t, f["psi"][outcome]
                    )
                    for seed, f in fits.items()
                ]
            )
            for policy in fit["scores"]
        }
        # Re-ranks the unseen rows alone, so its top 10% is a smaller slice of the population.
        result["unseen_in_train"][outcome] = budget_estimates(
            unseen_order, y[unseen], t[unseen], psi[unseen]
        )
        # Keeps the cutoff of the top 10% of all rows, so both parts face the same scores.
        result["seen_in_train_split"][outcome] = {
            "top_10_percent": seen_split(order[: round(0.1 * n)], seen, y, t, psi),
            "all_rows": seen_split(np.arange(n), seen, y, t, psi),
        }
    return result


def run_baseline(train: Rows, valid: Rows, seen: np.ndarray) -> dict[str, Any]:
    fits = {seed: fit_and_score(train, valid, seed) for seed in config.MODEL_SEEDS}
    main_seed = config.MODEL_SEEDS[0]
    fit, t = fits[main_seed], valid["treatment"]
    orders = policy_orders(fit["scores"], main_seed)
    top_percent = orders["conversion_model"][: round(config.GROUP_EDGES[1] * len(t))]
    return {
        "model_seeds": config.MODEL_SEEDS,
        "main_seed": main_seed,
        "train_rows": len(train["treatment"]),
        "validation_rows": len(t),
        "model_params": config.MODEL_PARAMS,
        "best_iterations": {seed: f["best_iterations"] for seed, f in fits.items()},
        "propensity": {
            "validation_auc": float(roc_auc_score(t, fit["e"])),
            "quantiles": dict(
                zip(
                    ["p01", "p50", "p99"],
                    np.quantile(fit["e"], [0.01, 0.5, 0.99]).tolist(),
                    strict=True,
                )
            ),
            "clip": config.PROPENSITY_CLIP,
            "clipped_rows": int(np.isin(fit["e"], config.PROPENSITY_CLIP).sum()),
        },
        "tied_rows": {name: evaluate.tied_rows(s) for name, s in fit["scores"].items()},
        "outcomes": {
            outcome: outcome_results(
                orders, valid[outcome], t, fit["psi"][outcome], [("conversion_model", "random")]
            )
            for outcome in config.OUTCOMES
        },
        "top_percent_diagnostics": {
            outcome: group_diagnostics(top_percent, valid[outcome], t, fit, outcome)
            for outcome in config.OUTCOMES
        },
        "sensitivity": sensitivity(fits, valid, seen),
    }


def main() -> None:
    path = config.FULL_PARQUET
    con = data.connect()
    try:
        train = data.load_rows(con, path, "train")
        valid = data.load_rows(con, path, "validation")
        seen = data.seen_in_train(con, path)
    finally:
        con.close()
    results = run_baseline(train, valid, seen)
    dataset = {"path": path.as_posix(), "source_sha256": config.DATA_SHA256}
    record.write_results("baseline", {**record.run_info(), "dataset": dataset, **results})


if __name__ == "__main__":
    main()
