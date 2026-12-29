# uplift-budget

Decide who to contact with an ad when the budget is fixed and each contact has a cost, and contact someone only when the expected gain is reliably above that cost.

Status: in development. All results so far are on the validation split; the test split has not been read. Every number here comes from `results.json` and is reproducible with one command.

## Problem

A marketer can contact at most a budget of B people. Each contact costs c, and one conversion is worth v, so the cost ratio is r = c / v. The goal is the contact list that maximises incremental conversions minus cost, with a 95% confidence interval on the estimated gain.

Uplift models rank people by how much a contact changes their behaviour. A ranking is not a decision: it does not say where to stop. This project turns uplift scores into a costed, budgeted decision and measures what that decision gains.

The arms in this data are not perfectly balanced (see Design decisions). The question is therefore: does the targeting decision hold after correcting for that imbalance? Every estimate is reported both as a plain difference between arms and as a doubly robust (AIPW) estimate that adjusts for the features.

Earlier work on the same data (Singh 2026) compares S-, T- and X-learners and a causal forest on the full dataset by Qini. This project does not repeat that comparison.

## Results

Validation split, 2,795,919 rows. Incremental conversions per 1,000 contacts with 95% intervals, for the top-scored share of the population. Models use seed 2026; across seeds 2026 to 2028 the top-10% AIPW estimate ranges from 8.72 to 8.76.

| Budget | Conversion model, AIPW | Conversion model, plain | Random, AIPW | Share of total gain, AIPW |
|---|---|---|---|---|
| Top 1% | 38.3 (27.8 to 48.9) | 30.5 (18.8 to 42.3) | 1.0 (-0.5 to 2.4) | 0.39 (0.31 to 0.47) |
| Top 5% | 15.1 (12.5 to 17.7) | 13.1 (10.1 to 16.0) | 1.3 (0.6 to 1.9) | 0.77 (0.71 to 0.83) |
| Top 10% | 8.8 (7.4 to 10.1) | 8.3 (6.8 to 9.8) | 1.1 (0.6 to 1.5) | 0.89 (0.84 to 0.94) |
| Top 20% | 4.7 (4.0 to 5.4) | 4.9 (4.2 to 5.7) | 1.0 (0.7 to 1.3) | 0.96 (0.92 to 0.99) |
| Everyone | 0.98 (0.84 to 1.13) | 1.15 (1.00 to 1.30) | 0.98 (0.84 to 1.13) | 1 |

On validation, the adjusted average effect is 14.6% below the plain difference on conversion and 28.5% below on visit (7.24 against 10.13 per 1,000). In the top 1% the adjusted estimate is 7.8 per 1,000 above the plain one (3.6 to 12.0), because the controls there have higher predicted baseline conversion than the treated rows. On conversion, neither the S-learner nor the T-learner beats the conversion model at the top 10%: the paired differences are -0.03 per 1,000 (-0.32 to 0.26) and -1.58 (-2.20 to -0.97), so the conversion model is kept. On visit, the secondary outcome, the same S-learner ranking gains 3.00 more visits per 1,000 contacts than the conversion model at the top 10% (1.15 to 4.84), and the T-learner is not clearly different (-2.00, -4.28 to 0.28). The decision rule is on conversion, so this does not change the choice.

**The budget decision holds after adjustment, but the pooled plain estimate overstates the total effect.** On validation, the adjusted and plain group estimates never lead a stopping rule to a different group, at any budget or cost from 0.1 to 10 per 1,000. Over all rows, the pooled plain estimate (1.15 per 1,000) is above the adjusted one (0.98) because it mixes score groups with different treated shares: the between-group part of the pooled estimate is 0.26 (0.22 to 0.31). Compared within each stopping group and weighted by population share, the plain estimate is 0.89.

The main policy, chosen on validation, is the adjusted point-estimate rule: contact group by group while the group's adjusted uplift is above the cost ratio. Stopping on the one-sided 95% lower bound is a cautious variant; on validation it never nets more, and in a simulation with known uplift it falls further short of the best possible net value. At a cost of 1 per 1,000 the main policy contacts the top 10%, and its net value exceeds contacting everyone by 0.79 per 1,000 members of the population (0.74 to 0.85). This validation figure is optimistic, because the same rows chose the cutoff. The plain columns of the table above are pooled over the budget.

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
  -> results.json and saved curves -> Streamlit budget simulator
```

## How to run

Commands are added with each milestone. Requirements: Python 3.12 and uv.

```
uv sync
uv run python -m uplift_budget.prepare
uv run python -m uplift_budget.baseline
uv run python -m uplift_budget.compare
uv run python -m uplift_budget.decide
```

`prepare` downloads the data (311 MB) to `data/raw`, checks its SHA-256, writes `data/criteo.parquet` with the split and `data/sample.parquet`, and writes the data checks to `results.json`.

`baseline` fits the propensity and outcome models on the training split, evaluates random targeting and the conversion model on the validation split, and writes the `baseline` section of `results.json`. It never reads the test split.

`compare` refits the same models, adds the S-learner and T-learner, applies the decision rule recorded in `docs/DEVELOPMENT.md` before the run, and writes the `uplift_models` section of `results.json`. It never reads the test split.

`decide` refits the seed-2026 models, applies the three stopping rules with adjusted and plain estimates over every budget and cost ratio on the validation split, runs the synthetic check against known uplift, and writes the `decision` section of `results.json`. It never reads the test split.

## Design decisions

- **Data.** Criteo Uplift v2.1 (13,979,592 rows, 12 hashed features, 85% treated in every split), checked against the SHA-256 published on Hugging Face. The Criteo page now redirects to Hugging Face, and its erratum could not be read. This file is likely the corrected v2.1 release, but that is unconfirmed. Measured rates on train and validation: conversion 0.309% treated and 0.194% control, visit 4.86% and 3.81%. These lifts differ from those reported in the 2021 paper.
- **Imbalance.** Treatment was randomised in the original tests, but the pooled arms differ on the features: over all rows, using features and treatment only, the largest absolute standardised mean difference is 0.049 (f3), and a classifier predicting treatment from the features reaches an AUC of 0.509 on validation (95% CI 0.508 to 0.510). A plain difference in means between arms may therefore be biased.
- **Outcomes.** Conversion is the primary outcome and visit the secondary. This was fixed before any modelling. Conversion matters more to the business but is rare (0.29% on train and validation), so its estimates are noisier.
- **Models.** Random targeting, a conversion model trained on the treated arm, an S-learner and a T-learner, all with LightGBM. The conversion model shows what is lost by ranking on likely buyers instead of on uplift. Every model uses bagging and is fitted with three seeds, so that refitting measures model variance; without row subsampling, LightGBM gives nearly the same model for any seed. The conversion model is the same model as the treated-arm conversion model inside the AIPW score, which saves a fit; this does not bias the evaluation, because every model is fitted on the training split and the scores are computed on other rows.
- **Split.** A seeded 60/20/20 split stratified by treatment and conversion, stored once. Early stopping and tuning use a slice of the training split. Validation is used only to choose the model and the cutoff. The test set is used once. A larger validation set would tighten the cutoffs; a larger training set would improve the models; 60/20/20 balances the two.
- **Cost.** The data has no costs, so cost enters as the ratio r = c / v, reported over 21 log-spaced values from 0.0001 to 0.01 (0.1 to 10 per 1,000 contacts).
- **Stopping rule.** Rows are ranked by score and grouped by population share: 0-1, 1-5, 5-10, 10-20, 20-50 and 50-100%. Contacting proceeds group by group and stops at the first group that fails. Three rules are compared: spend the full budget, stop when a group's point estimate is at or below r, and stop when its one-sided 95% lower bound is at or below r. The point-estimate rule with adjusted estimates is the main policy, chosen on validation; the lower-bound rule is a cautious variant, and the net value it gives up is reported as the price of caution. Plain estimates over several groups are built within each group and weighted by population share, because pooling groups with different treated shares biases them. The group uplift is measured on validation rather than taken from the model, because a threshold decision depends on the level of the uplift and model scores are not calibrated for that.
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
- Profit is expressed in units of conversion value for an assumed cost ratio, not in money.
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
