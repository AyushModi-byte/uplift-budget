# uplift-budget

With a fixed contact budget and an assumed cost per contact, who should get an ad, and where should contacting stop? On the held-out test split, ranking people with a plain conversion model and stopping at the first score group whose adjusted uplift is no longer above the cost beats contacting everyone by 0.79 net conversions per 1,000 people (95% interval 0.74 to 0.84), at an assumed cost of 1 conversion value per 1,000 contacts. Most of that gain comes from stopping at the top 10% rather than from avoiding a loss: at that cost, contacting everyone is close to break-even.

Data: Criteo Uplift v2.1, 13,979,592 rows, split 60/20/20. Every number below is stored in `results.json` with its date, commit, dataset hash and hardware.

## Results

Test split, 2,795,920 rows, read once with every model, ranking and stopping point fixed on validation. Conversion outcome, adjusted (AIPW) estimates with 95% intervals. Validation values are shown for comparison only: the stopping points were chosen on them, so their net values are optimistic.

| Result | Test | Validation |
|---|---|---|
| Main rule minus contacting everyone, net value per 1,000 people, budget 100%, cost 1 per 1,000 | 0.789 (0.737 to 0.841) | 0.793 (0.741 to 0.845) |
| Contacting everyone, net value per 1,000 people, cost 1 per 1,000 | 0.053 (-0.096 to 0.203) | -0.017 (-0.164 to 0.129) |
| Top 10% by conversion model, extra conversions per 1,000 contacts | 9.42 (8.02 to 10.82) | 8.76 (7.39 to 10.13) |
| Top 10%, minus random targeting at the same budget | 8.27 (6.94 to 9.61) | 7.68 (6.37 to 9.00) |
| Top 20%, extra conversions per 1,000 contacts | 4.99 (4.27 to 5.72) | 4.71 (4.00 to 5.42) |
| Top 20%, minus random targeting | 3.96 (3.31 to 4.61) | 3.69 (3.04 to 4.33) |
| Share of all extra conversions captured by the top 20% | 0.948 (0.915 to 0.980) | 0.958 (0.922 to 0.993) |
| Cautious rule minus main rule, per 1,000 people, cost 0.50 | -0.006 (-0.044 to 0.032) | -0.015 (-0.053 to 0.022) |
| Cautious rule minus main rule, cost 2.0 | 0.014 (-0.031 to 0.058) | -0.020 (-0.061 to 0.021) |
| Cautious rule minus main rule, cost 7.9 | -0.051 (-0.127 to 0.026) | -0.055 (-0.132 to 0.021) |
| Added after the test run: stop at 10% minus stop at 5%, per 1,000 people, cost 1, approximate interval | 0.036 (-0.009 to 0.080) | 0.069 (0.028 to 0.110) |
| Added after the test run: stop at 10% minus stop at 20%, cost 1, approximate interval | 0.044 (0.006 to 0.082) | 0.034 (-0.003 to 0.072) |

The main result was the one planned in advance, and its interval is above zero on test. The within-group plain estimate gives the same main result, 0.789 (0.737 to 0.841).

What the results do not show:

- **Neither uplift model beat the conversion model** (validation only; the uplift models were not run on test). At the top 10%, S-learner minus conversion model is -0.03 extra conversions per 1,000 contacts (-0.32 to 0.26) and T-learner minus conversion model is -1.58 (-2.20 to -0.97). The rule fixed before the run kept the simpler conversion model. On visit, the secondary outcome, the S-learner did gain 3.00 more visits per 1,000 contacts (1.15 to 4.84), but the decision is made on conversion.
- **The cautious rule showed no clear difference.** Stopping on the one-sided 95% lower bound instead of the point estimate changed net value by -0.051 to 0.014 per 1,000 people on test, and every interval includes zero. At the other 18 costs on the grid the two rules stop at the same group.
- **10% against 5% is inconclusive on test.** On validation, stopping at 10% beat stopping at 5%; on test the difference is 0.036 (-0.009 to 0.080). The 5-10% group's uplift on test, 1.72 per 1,000 contacts (0.83 to 2.61), is above the cost of 1 but not clearly. Going on to 20% is clearly worse on test. Both comparisons were added after the test run and were not in the committed plan; they are stored in their own section of `results.json`, `added_after_test_run`. Each is the population share of the group between the two stops times its uplift minus the cost, computed from the saved group estimates without reading data again. Their intervals are approximate: they ignore a small covariance, so they are close to, not exactly, paired intervals.
- **Contacting everyone is close to break-even at cost 1.** Its interval includes zero on both splits, so the main result measures the gain from stopping early, not from avoiding a loss.

![Net value by stopping point on the test split](docs/net_value.png)

The chart shows net value on test if contacting stops at each share of the ranked population, at a cost of 1 per 1,000 contacts. Net value is roughly flat from 5% to 20%, so 10% is a reasonable place to stop, not a proven optimum. Overlapping intervals do not by themselves say whether two stops differ; the comparisons are in the table above.

## Cost and net value

The data has no costs. Cost enters as an assumed ratio r = c / v, the cost of one contact over the value of one conversion, over 21 values from 0.1 to 10 per 1,000 contacts. Net value is extra conversions minus r times contacts, per member of the population, in units of conversion value. It is not money, and these results are not profit or real business impact: the conversion rates were altered by sampling (see Limitations).

## Architecture

```
Criteo csv.gz
  -> DuckDB, streamed      -> Parquet with a fixed split column (train 60 / validation 20 / test 20)
  -> balance checks        -> treatment share, standardised mean differences, treatment classifier AUC
  -> models (LightGBM)     -> propensity and per-arm outcome models on train; ranking models
  -> AIPW score per row    -> on validation and test, from models fitted on train only
  -> evaluation            -> uplift of any chosen rows = mean score; standard errors from the scores
  -> decision              -> stopping groups, three stopping rules, cost-ratio grid
  -> selection on validation, one run on test
  -> results.json          -> Streamlit budget simulator and README chart
```

## How to run

Requirements: Python 3.12 and uv.

```
uv sync --all-groups
uv run python -m uplift_budget.prepare
uv run python -m uplift_budget.baseline
uv run python -m uplift_budget.compare
uv run python -m uplift_budget.decide
uv run python -m uplift_budget.final
```

`prepare` downloads the data (311 MB) to `data/raw`, checks its SHA-256, writes `data/criteo.parquet` with the split and `data/sample.parquet`, and writes the data checks to `results.json`. `baseline`, `compare` and `decide` read only the training and validation splits and write the `baseline`, `uplift_models` and `decision` sections. `final` refits the frozen models, stops unless it reproduces the saved validation numbers, and then reads the test split once; it refuses to run again once test results exist, or from a working tree with uncommitted changes. `uv run python -m uplift_budget.final --rehearse` runs the validation check alone. `uv run python -m uplift_budget.posthoc` recomputes the two comparisons added after the test run from the saved group estimates and writes the `added_after_test_run` section; it reads no data and leaves the `final` section unchanged.

The budget simulator reads only the saved test results in `results.json`, so it needs no data files:

```
uv run streamlit run src/uplift_budget/app.py
```

Pick a budget and a cost; the page shows where the main rule stops, how many people it contacts, the extra conversions and the net value, each with a 95% interval, beside the cautious rule and spending the whole budget. `uv run python -m uplift_budget.simulator` redraws the chart above.

Checks: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest`. The tests use synthetic data only.

## Design decisions

- **Data.** Criteo Uplift v2.1 (13,979,592 rows, 12 hashed features, 85% treated in every split), checked against the SHA-256 published on Hugging Face. The Criteo page now redirects to Hugging Face, and its erratum could not be read. This file is likely the corrected v2.1 release, but that is unconfirmed. Measured rates on train and validation: conversion 0.309% treated and 0.194% control, visit 4.86% and 3.81%. These lifts differ from those reported in the 2021 paper.
- **Imbalance.** Treatment was randomised in the original tests, but the pooled arms differ on the features: over all rows, using features and treatment only, the largest absolute standardised mean difference is 0.049 (f3), and a classifier predicting treatment from the features reaches an AUC of 0.509 on validation (95% CI 0.508 to 0.510). A plain difference in means between arms may therefore be biased.
- **Outcomes.** Conversion is the primary outcome and visit the secondary. This was fixed before any modelling. Conversion is what a campaign aims at but is rare (0.29% on train and validation), so its estimates are noisier.
- **Models.** Random targeting, a conversion model trained on the treated arm, an S-learner and a T-learner, all with LightGBM. The conversion model shows what is lost by ranking on likely buyers instead of on uplift. Every model uses bagging and is fitted with three seeds, so that refitting measures model variance; without row subsampling, LightGBM gives nearly the same model for any seed. The conversion model is the same model as the treated-arm conversion model inside the AIPW score, which saves a fit; this does not bias the evaluation, because every model is fitted on the training split and the scores are computed on other rows.
- **Split.** A seeded 60/20/20 split stratified by treatment and conversion, stored once. Early stopping and tuning use a slice of the training split. Validation is used only to choose the model and the cutoff. The test set is used once. A larger validation set would tighten the cutoffs; a larger training set would improve the models; 60/20/20 balances the two.
- **Stopping rule.** Rows are ranked by score and grouped by population share: 0-1, 1-5, 5-10, 10-20, 20-50 and 50-100%. Contacting proceeds group by group and stops at the first group that fails. Three rules are compared: spend the full budget, stop when a group's point estimate is at or below r, and stop when its one-sided 95% lower bound is at or below r. The point-estimate rule with adjusted estimates is the main policy, chosen on validation; the lower-bound rule is a cautious variant, and the net value it gives up is reported as the price of caution. Plain estimates over several groups are built within each group and weighted by population share, because pooling groups with different treated shares biases them. The group uplift is measured on validation rather than taken from the model, because a threshold decision depends on the level of the uplift and model scores are not calibrated for that.
- **Simulator.** The page reads saved test results only, so it runs without the dataset and cannot drift from `results.json`. The cost of that choice is that budget and cost are limited to the saved grid (6 budgets, 21 costs) rather than any value.
- **Score ties.** Ties are broken in a seeded random order, and the number of tied rows is reported for each model, because tied scores make the top of the ranking arbitrary. On validation, 2,284,638 rows share their conversion-model score with another row, but no tied block crosses the 1, 5 or 10% cutoffs, and 20 tie orders leave every conversion estimate unchanged.
- **Estimator.** A propensity model and an outcome model per arm are fitted on the training split only. Each validation row then gets a doubly robust (AIPW) score, mu1 - mu0 + T(Y - mu1)/e - (1 - T)(Y - mu0)/(1 - e), which estimates that row's uplift without bias if either the propensity model or the outcome models are right. The uplift of any set of rows chosen from the features alone is the mean score of those rows. The plain difference between arms is reported beside every adjusted estimate. The propensity is clipped to [0.01, 0.99] to guard the weights; on this data it stays far inside that range.
- **Uncertainty.** The standard error of an estimate is the standard deviation of its row scores over the square root of their count. A paired comparison of two policies is the mean of a row-level difference over the whole evaluation set, so rows selected by both cancel. This replaced an earlier plan for a Poisson bootstrap on binned counts: the scores give the same answer in closed form, and the AIPW score is not a function of counts per bin. Both standard errors are tested against a row-level bootstrap. They cover evaluation uncertainty given the fitted models, not the noise of fitting them.
- **Balance.** Judged by effect size, not significance, because with millions of rows any tiny difference is significant. The thresholds were an AUC of 0.51 and an absolute standardised mean difference of 0.01. The measured imbalance exceeds the second, so the AIPW estimate is reported next to the plain difference for every result, not only as a sensitivity check.
- **Precision.** Before modelling, the expected standard error is computed for each budget and sample size. After the baselines it is recomputed with the measured base rates in the top-scored groups, which are higher than average. On validation, the conversion model's top 1% group has a standard error of 5.4 per 1,000 against 0.77 planned, but its uplift is 7 standard errors from zero against 1.5 planned.
- **Memory.** The compressed CSV is streamed into Parquet by DuckDB with a 4 GB memory limit, and features are stored as float32. The uncompressed CSV is never written to disk.

## Limitations

- The arms are imbalanced on the features. The AIPW estimate corrects only for imbalance the features can explain.
- Features are stored as float32, which merges some distinct values of f2 and f10. Tree models bin features coarsely, so the effect is expected to be small, but it has not been measured.
- Conversion and visit rates were altered by non-uniform negative sampling, so no real campaign size, lift or return on investment can be inferred.
- Features are hashed, so nothing can be said about what kind of customer a segment is.
- Treatment means being eligible for targeting, not seeing an ad. The estimates are intention-to-treat effects. Exposure is measured after treatment and is never used as a feature or filter.
- Several advertisers' tests were merged without labels, so no per-advertiser effect can be estimated.
- Results apply to this population and its two-week outcome window.
- Net value is in units of conversion value for an assumed cost ratio, not in money.
- Estimates for very small budgets (around 1% of the population) have wide intervals.
- On validation, 18.6% of rows have a feature vector that also appears in train, possibly the same users, but only 364 of them fall in the conversion model's top 10%, where their uplift (5.0 per 1,000, interval -4.3 to 14.3) is not above that of the other rows (8.8). They lower the average effect instead (0.07 per 1,000 against 1.19 for the other rows), so the absolute gain from a budget depends on how many such rows a population holds.

## Credits

- Data: Diemert, Betlei, Renaudin, Amini, Gregoir, Rahier. "A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling." arXiv:2111.10106. The dataset is downloaded from its official host and never redistributed. Its licence is stated as CC BY-SA 4.0 in the paper and CC BY-NC-SA 4.0 on the Hugging Face card; this project follows the stricter terms.
- Singh. "A Large-Scale Empirical Comparison of Meta-Learners and Causal Forests for Heterogeneous Treatment Effect Estimation in Marketing Uplift Modeling." arXiv:2604.06123. Prior comparison of meta-learners on this dataset.
- Li. "UpliftBench: Revealing Outcome-Regime and Objective Mismatch in Uplift Evaluation." arXiv:2608.00915. Evidence that ranking metrics can choose poor models for threshold decisions, which motivated measuring group uplift directly for the stopping rule.

- jofavalle, "incremental-targeting" (github.com/jofavalle/incremental-targeting, MIT). On the same data it compares top-K targeting by an S-learner with top-K by a conversion classifier and finds the conversion classifier as good or better, and it reports that propensity-weighted estimates of the average effect are about a quarter lower than the plain difference on visit. Both findings shaped this project's baselines and its choice to report an adjusted estimate everywhere.
- tachyurgy, "uplift-readout" (github.com/tachyurgy/uplift-readout, MIT). Computes a per-row AIPW score from cross-fitted propensity and outcome models and reads segment effects and uplift curves as means of that score. This project uses the same idea for the effect of each budget and stopping group.
- Rahul09-hash, "CausalLift" (github.com/Rahul09-hash/CausalLift, no licence stated). Caps targeting at a budget and stops effect-based policies when the estimated benefit falls below the cost, using point estimates. This project's stopping rules extend that idea with a lower confidence bound.

No code from these works is used.
