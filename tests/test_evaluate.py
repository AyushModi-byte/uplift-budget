from math import isclose

import numpy as np
import pytest

from uplift_budget import evaluate, models
from uplift_budget.rates import uplift_se


def confounded_rows(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows where x0 raises both the chance of treatment and the baseline outcome.

    The true uplift depends only on x1, so it is known for every row.
    """
    x = rng.normal(size=(n, 4)).astype(np.float32)
    propensity = 1 / (1 + np.exp(-(np.log(0.85 / 0.15) + x[:, 0])))
    t = (rng.random(n) < propensity).astype(np.int64)
    baseline = 1 / (1 + np.exp(-(-2.0 + x[:, 0])))
    uplift = 0.04 + 0.03 * np.tanh(x[:, 1])
    y = (rng.random(n) < baseline + t * uplift).astype(np.int64)
    return x, t, y, uplift


def scored_rows(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Confounded rows with AIPW scores from models fitted on separate rows."""
    rng = np.random.default_rng(seed)
    train_x, train_t, train_y, _ = confounded_rows(n, rng)
    x, t, y, uplift = confounded_rows(n, rng)
    treated_model, control_model = models.fit_arm_models(train_x, train_t, train_y, seed)
    psi = evaluate.aipw_scores(
        y,
        t,
        models.propensity(models.fit_classifier(train_x, train_t, seed), x),
        models.predict(treated_model, x),
        models.predict(control_model, x),
    )
    return x, t, y, np.column_stack([psi, uplift])


def test_aipw_recovers_the_true_uplift_where_the_plain_difference_is_biased() -> None:
    n = 100_000
    x, t, y, scores = scored_rows(n, seed=0)
    psi, uplift = scores[:, 0], scores[:, 1]
    top_fifth = evaluate.ranking(x[:, 1], np.random.default_rng(0))[: n // 5]

    for rows in (np.arange(n), top_fifth):
        estimate = evaluate.group_estimate(rows, y, t, psi)
        truth = uplift[rows].mean()
        aipw, plain = estimate["aipw"], estimate["plain"]
        assert aipw["ci95"][0] < truth < aipw["ci95"][1]
        assert plain["estimate"] - truth > 5 * plain["se"]


def test_plain_scores_give_the_difference_in_means_and_its_usual_standard_error() -> None:
    rng = np.random.default_rng(1)
    t = (rng.random(50_000) < 0.85).astype(np.int64)
    y = (rng.random(50_000) < np.where(t == 1, 0.06, 0.04)).astype(np.int64)
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()

    result = evaluate.summarize(evaluate.plain_scores(y, t))

    assert isclose(result["estimate"], p1 - p0, abs_tol=1e-12)
    expected_se = uplift_se(p1, p0, (t == 1).sum(), (t == 0).sum())
    assert isclose(result["se"], expected_se, rel_tol=1e-3)


def test_aipw_scores_match_the_formula_on_one_row_per_case() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0])
    t = np.array([1.0, 1.0, 0.0, 0.0])
    e = np.full(4, 0.8)
    mu1, mu0 = np.full(4, 0.5), np.full(4, 0.25)
    expected = [0.25 + 0.5 / 0.8, 0.25 - 0.5 / 0.8, 0.25 - 0.75 / 0.2, 0.25 + 0.25 / 0.2]
    assert np.allclose(evaluate.aipw_scores(y, t, e, mu1, mu0), expected)


def bootstrap_standard_errors(
    y: np.ndarray,
    t: np.ndarray,
    psi: np.ndarray,
    in_a: np.ndarray,
    in_b: np.ndarray,
    resamples: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Resample rows with replacement; each row keeps the sets it was chosen into.

    The budget share stays fixed, as it does in a real campaign.
    """
    share = in_a.mean()
    draws = []
    for _ in range(resamples):
        rows = rng.integers(0, len(y), len(y))
        a, b = rows[in_a[rows]], rows[in_b[rows]]
        plain_a = evaluate.plain_scores(y[a], t[a]).mean()
        plain_b = evaluate.plain_scores(y[b], t[b]).mean()
        plain_all = evaluate.plain_scores(y[rows], t[rows]).mean()
        draws.append(
            [
                psi[a].mean(),
                plain_a,
                psi[a].mean() - psi[b].mean(),
                plain_a - plain_b,
                share * psi[a].mean() / psi[rows].mean(),
                share * plain_a / plain_all,
            ]
        )
    sd = np.std(draws, axis=0, ddof=1)
    names = ["aipw", "plain", "aipw_paired", "plain_paired", "aipw_share", "plain_share"]
    return dict(zip(names, sd, strict=True))


def test_standard_errors_match_a_row_level_bootstrap() -> None:
    n = 20_000
    x, t, y, scores = scored_rows(n, seed=2)
    psi = scores[:, 0]
    rng = np.random.default_rng(2)
    # Two overlapping top-quarter policies, as two models' selections would overlap.
    rows_a = evaluate.ranking(x[:, 1], rng)[: n // 4]
    rows_b = evaluate.ranking(x[:, 1] + x[:, 2], rng)[: n // 4]
    in_a, in_b = np.isin(np.arange(n), rows_a), np.isin(np.arange(n), rows_b)

    single = evaluate.group_estimate(rows_a, y, t, psi)
    paired = evaluate.paired_difference(rows_a, rows_b, y, t, psi)
    share = evaluate.gain_share(rows_a, y, t, psi)
    analytic = {
        "aipw": single["aipw"]["se"],
        "plain": single["plain"]["se"],
        "aipw_paired": paired["aipw"]["se"],
        "plain_paired": paired["plain"]["se"],
        "aipw_share": share["aipw"]["se"],
        "plain_share": share["plain"]["se"],
    }
    bootstrap = bootstrap_standard_errors(y, t, psi, in_a, in_b, 1000, rng)

    for name, se in analytic.items():
        assert se == pytest.approx(bootstrap[name], rel=0.1), name


def test_paired_difference_is_the_difference_of_the_two_estimates() -> None:
    _, t, y, scores = scored_rows(5_000, seed=3)
    psi = scores[:, 0]
    rows_a, rows_b = np.arange(0, 1000), np.arange(500, 2000)

    paired = evaluate.paired_difference(rows_a, rows_b, y, t, psi)
    a = evaluate.group_estimate(rows_a, y, t, psi)
    b = evaluate.group_estimate(rows_b, y, t, psi)

    for kind in ("aipw", "plain"):
        expected = a[kind]["estimate"] - b[kind]["estimate"]
        assert isclose(paired[kind]["estimate"], expected, abs_tol=1e-12)


def test_identical_policies_differ_by_exactly_zero() -> None:
    _, t, y, scores = scored_rows(5_000, seed=4)
    rows = np.arange(1000)
    paired = evaluate.paired_difference(rows, rows, y, t, scores[:, 0])
    assert paired["aipw"]["estimate"] == 0.0
    assert paired["aipw"]["se"] == 0.0


def test_ranking_orders_by_score_and_breaks_ties_by_seed() -> None:
    score = np.array([0.1, 0.5, 0.5, 0.5, 0.9])
    first = evaluate.ranking(score, np.random.default_rng(0))
    assert first[0] == 4 and first[-1] == 0
    assert set(first[1:4]) == {1, 2, 3}
    orders = {tuple(evaluate.ranking(score, np.random.default_rng(s))) for s in range(20)}
    assert len(orders) > 1
    assert evaluate.tied_rows(score) == 3


def test_policy_estimates_cover_each_budget_and_group() -> None:
    _, t, y, scores = scored_rows(10_000, seed=5)
    order = np.arange(10_000)
    result = evaluate.policy_estimates(order, y, t, scores[:, 0], (0.0, 0.1, 0.5, 1.0))
    assert [b["rows"] for b in result["budgets"]] == [1000, 5000, 10_000]
    assert [g["rows"] for g in result["groups"]] == [1000, 4000, 5000]
    assert result["groups"][0]["aipw"] == result["budgets"][0]["aipw"]


def test_gain_share_is_the_budget_times_the_ratio_of_uplifts() -> None:
    _, t, y, scores = scored_rows(10_000, seed=6)
    psi = scores[:, 0]
    rows = np.arange(2500)
    share = evaluate.gain_share(rows, y, t, psi)
    expected = 0.25 * psi[rows].mean() / psi.mean()
    assert isclose(share["aipw"]["estimate"], expected, rel_tol=1e-12)
    everyone = evaluate.gain_share(np.arange(10_000), y, t, psi)
    assert isclose(everyone["aipw"]["estimate"], 1.0)
    assert everyone["aipw"]["se"] < 1e-12


def test_gap_is_the_aipw_estimate_minus_the_plain_estimate() -> None:
    _, t, y, scores = scored_rows(5_000, seed=7)
    result = evaluate.group_estimate(np.arange(2000), y, t, scores[:, 0])
    expected = result["aipw"]["estimate"] - result["plain"]["estimate"]
    assert isclose(result["aipw_minus_plain"]["estimate"], expected, abs_tol=1e-12)


def test_ties_at_cutoff_counts_the_block_that_straddles_it() -> None:
    score = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    order = evaluate.ranking(score, np.random.default_rng(0))
    assert evaluate.ties_at_cutoff(score, order, 2) == {"tied_rows": 3, "tied_inside": 1}
    assert evaluate.ties_at_cutoff(score, order, 1) == {"tied_rows": 1, "tied_inside": 1}


def test_plain_scores_reject_rows_from_one_arm() -> None:
    with pytest.raises(ValueError, match="Both arms"):
        evaluate.plain_scores(np.array([1, 0]), np.array([1, 1]))


def test_qini_is_the_average_gain_over_random_targeting_at_evenly_spaced_budgets() -> None:
    n, points = 10_000, 10
    x, t, y, scores = scored_rows(n, seed=8)
    psi = scores[:, 0]
    order = evaluate.ranking(x[:, 1], np.random.default_rng(8))

    qini = evaluate.qini_rows(order, y, t, psi, points)

    shares = np.arange(1, points + 1) / points
    gains = [s * (psi[order[: round(s * n)]].mean() - psi.mean()) for s in shares]
    assert isclose(qini["aipw"].mean(), np.mean(gains), rel_tol=1e-9)
    plain_all = evaluate.plain_scores(y, t).mean()
    plain_gains = [
        s
        * (
            evaluate.plain_scores(y[order[: round(s * n)]], t[order[: round(s * n)]]).mean()
            - plain_all
        )
        for s in shares
    ]
    assert isclose(qini["plain"].mean(), np.mean(plain_gains), rel_tol=1e-9)


def test_qini_is_positive_for_the_true_uplift_order_and_near_zero_for_a_random_one() -> None:
    n = 50_000
    _, t, y, scores = scored_rows(n, seed=9)
    psi, uplift = scores[:, 0], scores[:, 1]
    rng = np.random.default_rng(9)

    best = evaluate.summarize(
        evaluate.qini_rows(evaluate.ranking(uplift, rng), y, t, psi, 20)["aipw"]
    )
    random = evaluate.summarize(evaluate.qini_rows(rng.permutation(n), y, t, psi, 20)["aipw"])

    assert best["ci95"][0] > 0
    assert abs(random["estimate"]) < 3 * random["se"]


def test_qini_standard_error_matches_a_row_level_bootstrap() -> None:
    n, points = 5_000, 10
    x, t, y, scores = scored_rows(n, seed=10)
    psi = scores[:, 0]
    rng = np.random.default_rng(10)
    order = evaluate.ranking(x[:, 1], rng)
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n)

    analytic = evaluate.summarize(evaluate.qini_rows(order, y, t, psi, points)["aipw"])["se"]
    draws = []
    for _ in range(500):
        rows = rng.integers(0, n, n)
        rows = rows[np.argsort(position[rows], kind="stable")]
        resampled = psi[rows]
        draws.append(
            np.mean(
                [
                    s * (resampled[: round(s * n)].mean() - resampled.mean())
                    for s in np.arange(1, points + 1) / points
                ]
            )
        )

    assert analytic == pytest.approx(np.std(draws, ddof=1), rel=0.15)


def two_groups_without_effect(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """No uplift anywhere, but the high-rate first half has a higher treated share."""
    rng = np.random.default_rng(11)
    first = np.arange(n) < n // 2
    t = (rng.random(n) < np.where(first, 0.95, 0.75)).astype(np.int64)
    y = (rng.random(n) < np.where(first, 0.3, 0.05)).astype(np.int64)
    return np.arange(n), y, t


def test_pooling_groups_with_different_treated_shares_biases_only_the_pooled_estimate() -> None:
    n = 200_000
    order, y, t = two_groups_without_effect(n)
    within = evaluate.within_group_plain_scores(order, y, t, (0.0, 0.5, 1.0))

    result = evaluate.plain_decomposition(order, y, t, np.zeros(n), within)

    pooled, part_in, part_between = (
        result[k]["estimate"] for k in ("pooled", "within_group", "between_group")
    )
    assert isclose(pooled, part_in + part_between, abs_tol=1e-12)
    assert pooled > 5 * result["pooled"]["se"]
    assert abs(part_in) < 3 * result["within_group"]["se"]


def test_within_group_plain_scores_weight_each_group_by_its_share_of_the_rows() -> None:
    order, y, t = two_groups_without_effect(10_000)
    within = evaluate.within_group_plain_scores(order, y, t, (0.0, 0.5, 1.0))
    halves = [order[:5000], order[5000:]]
    expected = np.mean([y[h][t[h] == 1].mean() - y[h][t[h] == 0].mean() for h in halves])
    assert isclose(within.mean(), expected, abs_tol=1e-12)
    single = evaluate.plain_decomposition(halves[0], y, t, np.zeros(10_000), within)
    assert abs(single["between_group"]["estimate"]) < 1e-12
