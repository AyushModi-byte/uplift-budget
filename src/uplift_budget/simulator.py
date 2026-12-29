"""Budget simulator logic: reads the saved test results only, never the data.

Run `python -m uplift_budget.simulator` to redraw the README chart.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from uplift_budget import config

if TYPE_CHECKING:
    from matplotlib.figure import Figure

RULE_LABELS = {
    "point_adjusted": "Main rule: stop when adjusted uplift is at or below the cost",
    "lower_adjusted": "Cautious rule: stop when the lower 95% bound is at or below the cost",
    "full_budget": "Spend the whole budget",
}
CHART_PATH = Path("docs/net_value.png")


def load_test(path: Path = config.RESULTS_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text())["final"]["test"])


def net_value_entry(test: dict[str, Any], budget: float, cost: float) -> dict[str, Any]:
    for entry in test["net_value"]:
        if entry["budget"] == budget and entry["cost_ratio"] == cost:
            return dict(entry)
    raise KeyError(f"no saved result for budget {budget} and cost {cost}")


def rule_outcome(test: dict[str, Any], budget: float, cost: float, rule: str) -> dict[str, Any]:
    """Stop, contacts, extra conversions and net value of one rule on the test split.

    Net value is per member of the population; contacting a share s at cost r costs r * s, so
    extra conversions are net value plus that cost. The cost is fixed once the stop is known,
    so the interval moves with the estimate.
    """
    result = net_value_entry(test, budget, cost)[rule]
    rows = test["rows"]
    stop = result["stop"]
    net = result["aipw"]
    contact_cost = cost * stop
    return {
        "stop": stop,
        "contacts": round(stop * rows),
        "extra_conversions": [(v + contact_cost) * rows for v in (net["estimate"], *net["ci95"])],
        "net_value": [v * rows for v in (net["estimate"], *net["ci95"])],
        "net_value_per_1000": [v * 1000 for v in (net["estimate"], *net["ci95"])],
    }


def net_value_by_stop(test: dict[str, Any], budget: float, cost: float) -> list[dict[str, Any]]:
    """Net value per 1,000 of the population for every stopping point up to the budget."""
    return [
        {
            "stop": b,
            "net_value_per_1000": rule_outcome(test, b, cost, "full_budget")["net_value_per_1000"],
        }
        for b in config.BUDGETS
        if b <= budget
    ]


def net_value_figure(test: dict[str, Any], budget: float, cost: float) -> "Figure":
    # Imported here so that the Streamlit page, which draws its own chart, never loads it.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = net_value_by_stop(test, budget, cost)
    chosen = rule_outcome(test, budget, cost, "point_adjusted")["stop"]
    labels = [f"{p['stop']:.0%}" for p in points]
    estimates = [p["net_value_per_1000"][0] for p in points]
    errors = [
        [p["net_value_per_1000"][0] - p["net_value_per_1000"][1] for p in points],
        [p["net_value_per_1000"][2] - p["net_value_per_1000"][0] for p in points],
    ]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.errorbar(
        labels,
        estimates,
        yerr=errors,
        fmt="o",
        color="#257de0",
        markersize=7,
        elinewidth=2,
        capsize=4,
    )
    for label, point in zip(labels, points, strict=True):
        if point["stop"] == chosen:
            ax.annotate(
                "main rule stops here",
                (label, point["net_value_per_1000"][1]),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                va="top",
                color="#191919",
            )
    ax.set_xlabel("Contact the top-scored share of the population, then stop")
    ax.set_ylabel("Net value per 1,000 people\n(conversion values)")
    ax.set_title(
        f"Test split, cost {cost * 1000:.2g} per 1,000 contacts (assumed), 95% intervals",
        color="#191919",
        fontsize=11,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main() -> None:
    fig = net_value_figure(load_test(), 1.0, config.MAIN_COST_RATIO)
    fig.savefig(CHART_PATH)
    print(f"wrote {CHART_PATH}")


if __name__ == "__main__":
    main()
