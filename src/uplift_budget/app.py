"""Budget simulator page. Run with `streamlit run src/uplift_budget/app.py`."""

import streamlit as st

from uplift_budget import config, simulator


def interval(values: list[float], digits: int) -> str:
    estimate, low, high = values
    return f"{estimate:,.{digits}f} ({low:,.{digits}f} to {high:,.{digits}f})"


test = simulator.load_test()
rows = test["rows"]

st.title("Budget simulator")
st.write(
    f"Saved test results: {rows:,} people, ranked by the conversion model. Stopping points were "
    "chosen on validation and applied once to the test split. Estimates are adjusted (AIPW) "
    "with 95% intervals. The cost is an assumed ratio, the cost of one contact over the value "
    "of one conversion; net value is in conversion values, not money."
)

budget = st.select_slider(
    "Budget: the most you may contact, as a share of the population",
    options=list(config.BUDGETS),
    value=1.0,
    format_func=lambda b: f"{b:.0%}",
)
cost = st.select_slider(
    "Assumed cost of 1,000 contacts, in conversion values",
    options=list(config.COST_RATIOS),
    value=config.MAIN_COST_RATIO,
    format_func=lambda c: f"{c * 1000:.2g}",
)

main = simulator.rule_outcome(test, budget, cost, "point_adjusted")
st.subheader(f"Main rule: contact the top {main['stop']:.0%}, then stop")
left, middle, right = st.columns(3)
left.metric("Contacts", f"{main['contacts']:,}")
middle.metric("Extra conversions", f"{main['extra_conversions'][0]:,.0f}")
right.metric("Net value", f"{main['net_value'][0]:,.0f}")
st.caption(
    f"95% intervals: extra conversions {interval(main['extra_conversions'], 0)}; "
    f"net value {interval(main['net_value'], 0)}, "
    f"or {interval(main['net_value_per_1000'], 3)} per 1,000 people."
)

st.subheader("All three rules at this budget and cost")
st.table(
    [
        {
            "Rule": label,
            "Stop at": f"{o['stop']:.0%}",
            "Contacts": f"{o['contacts']:,}",
            "Extra conversions (95% interval)": interval(o["extra_conversions"], 0),
            "Net value (95% interval)": interval(o["net_value"], 0),
        }
        for rule, label in simulator.RULE_LABELS.items()
        for o in [simulator.rule_outcome(test, budget, cost, rule)]
    ]
)
points = simulator.net_value_by_stop(test, budget, cost)
st.vega_lite_chart(
    {
        "data": {
            "values": [
                {
                    "stop": f"{p['stop']:.0%}",
                    "estimate": p["net_value_per_1000"][0],
                    "low": p["net_value_per_1000"][1],
                    "high": p["net_value_per_1000"][2],
                }
                for p in points
            ]
        },
        "encoding": {
            "x": {
                "field": "stop",
                "type": "ordinal",
                "sort": None,
                "title": "Contact the top-scored share, then stop",
                "axis": {"labelAngle": 0},
            },
            "tooltip": [
                {"field": "stop", "title": "Stop at"},
                {"field": "estimate", "format": ".3f", "title": "Net value per 1,000"},
                {"field": "low", "format": ".3f", "title": "95% low"},
                {"field": "high", "format": ".3f", "title": "95% high"},
            ],
        },
        "layer": [
            {
                "mark": {"type": "rule", "strokeWidth": 2, "color": "#338ced"},
                "encoding": {
                    "y": {
                        "field": "low",
                        "type": "quantitative",
                        "title": "Net value per 1,000 people",
                    },
                    "y2": {"field": "high"},
                },
            },
            {
                "mark": {"type": "point", "filled": True, "size": 90, "color": "#338ced"},
                "encoding": {"y": {"field": "estimate", "type": "quantitative"}},
            },
            {
                "mark": {"type": "rule", "color": "#999999"},
                "encoding": {"y": {"datum": 0}},
            },
        ],
    },
    width="stretch",
)
st.caption(
    "Each point stops at that share whatever the rule says. Overlapping intervals do not "
    "settle whether two stops differ; the README gives paired comparisons. Counts refer to "
    "this test split, whose conversion rates were altered by sampling, so they do not scale "
    "to a real campaign."
)
