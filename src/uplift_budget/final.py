"""Run the test plan in docs/DEVELOPMENT.md, reading the test split once.

Run with: uv run python -m uplift_budget.final
Rehearse on validation alone with: uv run python -m uplift_budget.final --rehearse

Both refit the frozen models on train and re-evaluate validation with the stopping points
saved in results.json, and stop unless every saved validation number is reproduced. Only
then does the full run read the test split. It refuses to start from a working tree with
uncommitted changes, or when test results already exist, so the test split is read by one
run from a known commit. Nothing is chosen on test.
"""

import argparse
import json
from typing import Any

from uplift_budget import baseline, config, data, decide, evaluate, models, record
from uplift_budget.models import Rows

SECTION = "final"


def evaluate_split(train: Rows, rows: Rows, stops: list[dict[str, float]]) -> dict[str, Any]:
    """Every planned estimate on one split, with the frozen stopping points."""
    seed = config.MODEL_SEEDS[0]
    fit = models.fit_and_score(train, rows, seed)
    orders = baseline.policy_orders(fit["scores"], seed)
    y, t, psi = rows["conversion"], rows["treatment"], fit["psi"]["conversion"]
    n = len(y)
    # Each policy's plain scores are computed within its own stopping groups.
    within = {
        name: evaluate.within_group_plain_scores(order, y, t, config.GROUP_EDGES)
        for name, order in orders.items()
    }
    order = orders["conversion_model"]
    estimates = evaluate.policy_estimates(order, y, t, psi, config.GROUP_EDGES)
    judges = {"aipw": psi, "plain": within["conversion_model"]}
    minus_random: list[dict[str, Any]] = []
    within_budgets: list[dict[str, Any]] = []
    for share in config.BUDGETS:
        chosen = {name: o[evaluate.row_range(n, 0.0, share)] for name, o in orders.items()}
        model, random = chosen["conversion_model"], chosen["random"]
        minus_random.append(
            {"share": share, **evaluate.paired_difference(model, random, y, t, psi)}
        )
        within_budgets.append(
            {
                "share": share,
                "conversion_model": evaluate.summarize(within["conversion_model"][model]),
                "conversion_model_minus_random": evaluate.paired_mean_difference(
                    model, within["conversion_model"][model], random, within["random"][random], n
                ),
            }
        )
    return {
        "rows": n,
        "groups": estimates["groups"],
        "budgets": estimates["budgets"],
        "conversion_model_minus_random": minus_random,
        "plain_within_group": within_budgets,
        "gain_share": decide.gain_shares(order, y, t, judges),
        "net_value": decide.net_values(order, judges, stops),
    }


def max_difference(new: Any, saved: Any) -> float:
    """Largest absolute difference between two results of the same shape."""
    if isinstance(new, dict) and isinstance(saved, dict):
        if new.keys() != saved.keys():
            return float("inf")
        return max((max_difference(new[k], saved[k]) for k in new), default=0.0)
    if isinstance(new, list) and isinstance(saved, list):
        if len(new) != len(saved):
            return float("inf")
        return max((max_difference(a, b) for a, b in zip(new, saved, strict=True)), default=0.0)
    if isinstance(new, bool) or isinstance(saved, bool) or isinstance(new, str):
        return 0.0 if new == saved else float("inf")
    return abs(float(new) - float(saved))


def rehearsal_differences(validation: dict[str, Any], saved: dict[str, Any]) -> dict[str, float]:
    """How far the rehearsed validation results are from those saved by earlier milestones."""
    decision = saved["decision"]["validation"]
    conversion = saved["baseline"]["outcomes"]["conversion"]
    new = json.loads(json.dumps(validation))
    pairs = {
        "groups": (new["groups"], decision["groups"]),
        "stops": (decide.stopping_points(validation["groups"]), decision["stops"]),
        "gain_share": (new["gain_share"], decision["gain_share"]),
        "net_value": (new["net_value"], decision["net_value"]),
        "budgets": (new["budgets"], conversion["policies"]["conversion_model"]["budgets"]),
        "conversion_model_minus_random": (
            new["conversion_model_minus_random"],
            conversion["conversion_model_minus_random"],
        ),
    }
    return {name: max_difference(a, b) for name, (a, b) in pairs.items()}


def at_share(entries: list[dict[str, Any]], share: float, key: str = "share") -> dict[str, Any]:
    return next(e for e in entries if e[key] == share)


def planned(result: dict[str, Any]) -> dict[str, Any]:
    """The main and secondary results named in the test plan."""
    net = {(e["budget"], e["cost_ratio"]): e for e in result["net_value"]}
    main = net[(1.0, config.MAIN_COST_RATIO)]["point_adjusted_minus_full_budget"]
    top = []
    for share in config.TOP_BUDGETS:
        budget = at_share(result["budgets"], share)
        within = at_share(result["plain_within_group"], share)
        difference = at_share(result["conversion_model_minus_random"], share)
        top.append(
            {
                "share": share,
                "uplift": {
                    "aipw": budget["aipw"],
                    "plain": within["conversion_model"],
                    "plain_pooled": budget["plain"],
                },
                "minus_random": {
                    "aipw": difference["aipw"],
                    "plain": within["conversion_model_minus_random"],
                    "plain_pooled": difference["plain"],
                },
            }
        )
    caution = []
    for cost in config.CAUTION_COST_RATIOS:
        entry = net[(1.0, cost)]
        caution.append(
            {
                "cost_ratio": cost,
                "stop_lower_adjusted": entry["lower_adjusted"]["stop"],
                "stop_point_adjusted": entry["point_adjusted"]["stop"],
                **entry["lower_adjusted_minus_point_adjusted"],
            }
        )
    return {
        "main": {
            "budget": 1.0,
            "cost_ratio": config.MAIN_COST_RATIO,
            **main,
            "success": main["aipw"]["ci95"][0] > 0,
        },
        "top": top,
        "gain_share": at_share(result["gain_share"], config.GAIN_SHARE_BUDGET, "budget"),
        "price_of_caution": caution,
    }


def interval(s: dict[str, Any], scale: float) -> str:
    low, high = s["ci95"]
    return f"{s['estimate'] * scale:8.3f} ({low * scale:.3f} to {high * scale:.3f})"


def report(columns: dict[str, dict[str, Any]]) -> str:
    """Planned results side by side; uplift and net value per 1,000, shares as fractions."""
    lines = []

    def row(name: str, pick: Any, scale: float = 1000.0) -> None:
        cells = "  ".join(f"{label}: {interval(pick(p), scale)}" for label, p in columns.items())
        lines.append(f"{name:42s} {cells}")

    for k in evaluate.ESTIMATORS:
        row(f"main, point adjusted - everyone, {k}", lambda p, k=k: p["main"][k])
    for i, share in enumerate(config.TOP_BUDGETS):
        for k in ("aipw", "plain", "plain_pooled"):
            row(f"top {share:.0%} uplift, {k}", lambda p, i=i, k=k: p["top"][i]["uplift"][k])
            row(
                f"top {share:.0%} minus random, {k}",
                lambda p, i=i, k=k: p["top"][i]["minus_random"][k],
            )
    for k in ("aipw", "plain", "plain_pooled"):
        row(f"gain share top 20%, {k}", lambda p, k=k: p["gain_share"][k], 1.0)
    for i, cost in enumerate(config.CAUTION_COST_RATIOS):
        for k in evaluate.ESTIMATORS:
            row(
                f"caution r={cost * 1000:.2f}, {k}",
                lambda p, i=i, k=k: p["price_of_caution"][i][k],
            )
    success = "  ".join(f"{label}: {p['main']['success']}" for label, p in columns.items())
    lines.append(f"{'main interval above zero':42s} {success}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="validation only, no test")
    rehearse = parser.parse_args().rehearse

    saved = json.loads(config.RESULTS_PATH.read_text())
    if not rehearse:
        if record.git_commit()["dirty"]:
            raise SystemExit("Commit every change before reading the test split.")
        if "test" in saved.get(SECTION, {}):
            raise SystemExit("Test results already exist; the test split is read only once.")
    stops = saved["decision"]["validation"]["stops"]
    path = config.FULL_PARQUET
    con = data.connect()
    try:
        train = data.load_rows(con, path, "train")
        validation = evaluate_split(train, data.load_rows(con, path, "validation"), stops)
        differences = rehearsal_differences(validation, saved)
        print(json.dumps(differences, indent=2))
        if max(differences.values()) > config.REHEARSAL_TOLERANCE:
            raise SystemExit("Rehearsal does not reproduce the saved validation results.")
        if rehearse:
            print(report({"validation": planned(validation)}))
            return
        test = evaluate_split(train, data.load_rows(con, path, "test"), stops)
    finally:
        con.close()
    columns = {"validation": planned(validation), "test": planned(test)}
    print(report(columns))
    record.write_results(
        SECTION,
        {
            **record.run_info(),
            "dataset": {"path": path.as_posix(), "source_sha256": config.DATA_SHA256},
            "test_plan": "docs/DEVELOPMENT.md, Test plan",
            "model_seed": config.MODEL_SEEDS[0],
            "stops_from": "decision.validation.stops",
            "rehearsal_max_abs_difference": differences,
            "planned": columns,
            "validation": validation,
            "test": test,
            "note": "validation net values are optimistic: the cutoffs were chosen on them",
        },
    )


if __name__ == "__main__":
    main()
