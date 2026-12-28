# uplift-budget

Decide who to contact with an ad when the budget is fixed and each contact has a cost, and contact someone only when the expected gain is reliably above that cost.

Status: in development. There are no results yet. Every number added here will come from `results.json` and be reproducible with one command.

## Problem

A marketer can contact at most a budget of B people. Each contact costs c, and one conversion is worth v, so the cost ratio is r = c / v. The goal is the contact list that maximises incremental conversions minus cost, with a 95% confidence interval on the estimated gain.

Uplift models rank people by how much a contact changes their behaviour. A ranking is not a decision: it does not say where to stop. This project turns uplift scores into a costed, budgeted decision and measures, on randomised data, what that decision gains.

Earlier work on the same data (Singh 2026) compares S-, T- and X-learners and a causal forest on the full dataset by Qini. This project does not repeat that comparison. Its contribution is the budget decision with a stopping rule.

## Results

No results yet.

## Architecture

```
Criteo csv.gz
  -> DuckDB, streamed      -> Parquet with a fixed split column (train 60 / validation 20 / test 20)
  -> balance checks        -> treatment share, standardised mean differences, treatment classifier AUC
  -> models (LightGBM)     -> scores on validation and test
  -> binned statistics     -> counts per score bin, arm and outcome
  -> evaluation            -> uplift curves, Qini, policy value, Poisson bootstrap intervals
  -> decision              -> stopping groups, three stopping rules, cost-ratio grid
  -> selection on validation, one run on test
  -> results.json and saved curves -> Streamlit budget simulator
```

## How to run

Commands are added with each milestone. Requirements: Python 3.12 and uv.

```
uv sync
```

## Design decisions

- **Data.** Criteo Uplift (13,979,592 rows, 12 hashed features, 85% treated). Treatment was randomised, so the uplift in any group of rows can be estimated without bias as the difference in mean outcome between arms.
- **Outcomes.** Conversion is the primary outcome and visit the secondary. This was fixed before any modelling. Conversion matters more to the business but is rare (0.29%), so its estimates are noisier.
- **Models.** Random targeting, a conversion model trained on the treated arm, an S-learner and a T-learner, all with LightGBM. The conversion model shows what is lost by ranking on likely buyers instead of on uplift.
- **Split.** A seeded 60/20/20 split stratified by treatment and conversion, stored once. Early stopping and tuning use a slice of the training split. Validation is used only to choose the model and the cutoff. The test set is used once. A larger validation set would tighten the cutoffs; a larger training set would improve the models; 60/20/20 balances the two.
- **Cost.** The data has no costs, so cost enters as the ratio r = c / v, reported over a log-spaced range from 0.0001 to 0.01.
- **Stopping rule.** Rows are ranked by score and grouped by population share: 0-1, 1-5, 5-10, 10-20, 20-50 and 50-100%. Contacting proceeds group by group and stops at the first group that fails. Three rules are compared: spend the full budget, stop when a group's point estimate is at or below r, and stop when its one-sided 95% lower bound is at or below r. The group uplift is measured on validation rather than taken from the model, because a threshold decision depends on the level of the uplift and model scores are not calibrated for that.
- **Score ties.** Ties are broken in a seeded random order, and the number of tied rows is reported for each model, because tied scores make the top of the ranking arbitrary.
- **Bootstrap.** A Poisson bootstrap on cell counts instead of on rows. For a single model, counts per score bin, arm and outcome are resampled. For a paired comparison at a given budget, rows are cross-tabulated by membership (selected by both models, only by A, only by B), arm and outcome, and Poisson counts are drawn on those cells so both models see the same resample. This makes each replicate cheap enough for 2,000 replicates on millions of rows, and it is tested against a row-level bootstrap on a small sample. The bootstrap covers evaluation uncertainty; three training seeds cover model variance.
- **Balance.** Judged by effect size, not significance, because with millions of rows any tiny difference is significant. If the treatment classifier AUC is above 0.51 or any standardised mean difference is above 0.01 in absolute value, a propensity-weighted estimate is added as a sensitivity check.
- **Precision.** Before modelling, the expected standard error is computed for each budget and sample size. After the baselines it is recomputed with the measured base rates in the top-scored groups, which are higher than average.
- **Memory.** The compressed CSV is streamed into Parquet by DuckDB with a 4 GB memory limit, and features are stored as float32. The uncompressed CSV is never written to disk.

## Limitations

- Conversion and visit rates were altered by non-uniform negative sampling, so no real campaign size, lift or return on investment can be inferred.
- Features are hashed, so nothing can be said about what kind of customer a segment is.
- Treatment means being eligible for targeting, not seeing an ad. The estimates are intention-to-treat effects. Exposure is measured after treatment and is never used as a feature or filter.
- Several advertisers' tests were merged without labels, so no per-advertiser effect can be estimated.
- Results apply to this population and its two-week outcome window.
- Profit is expressed in units of conversion value for an assumed cost ratio, not in money.
- Estimates for very small budgets (around 1% of the population) have wide intervals.

## Credits

- Data: Diemert, Betlei, Renaudin, Amini, Gregoir, Rahier. "A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling." arXiv:2111.10106. The dataset is downloaded from its official host and never redistributed. Its licence is stated as CC BY-SA 4.0 in the paper and CC BY-NC-SA 4.0 on the Hugging Face card; this project follows the stricter terms.
- Singh. "A Large-Scale Empirical Comparison of Meta-Learners and Causal Forests for Heterogeneous Treatment Effect Estimation in Marketing Uplift Modeling." arXiv:2604.06123. Prior comparison of meta-learners on this dataset.
- Li. "UpliftBench: Revealing Outcome-Regime and Objective Mismatch in Uplift Evaluation." arXiv:2608.00915. Evidence that ranking metrics can choose poor models for threshold decisions, which motivated measuring group uplift directly for the stopping rule.

No code from these works is used.
