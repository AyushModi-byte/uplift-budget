# uplift-budget

[![CI](https://github.com/AyushModi-byte/uplift-budget/actions/workflows/ci.yml/badge.svg)](https://github.com/AyushModi-byte/uplift-budget/actions/workflows/ci.yml)

**Contact only the top 10%. On 2.8M held-out users, this beat contacting everyone by 0.79 net conversions per 1,000 people, assuming one conversion is worth 1,000 contacts.**

![Budget simulator: with a 100% budget, raising the assumed contact cost from 1 to 3.2 and then 10 moves the stopping point from the top 10% to 5% and 1%; lowering it to 0.5 and 0.1 moves it to 20% and 50%. Contacts, extra conversions and net value update with 95% intervals.](docs/demo.gif)

The budget simulator reading the saved test results: a higher contact cost stops earlier, a lower one stops later.

- **Most of the gain comes from stopping early.** At this cost, contacting everyone is close to break-even on test: 0.053 net conversions per 1,000 people (-0.096 to 0.203).
- **Ranking by likely buyers was as good as ranking by uplift.** On validation, neither the S-learner nor the T-learner beat the plain conversion model, so the simpler model was kept.
- **10% is a reasonable stop, not a proven optimum.** Net value is roughly flat from 5% to 20%: on test, 10% against 5% is inconclusive, and the cautious stopping rule made no clear difference at any cost tested.

## Results

The planned main result holds on test: its interval is above zero, and the within-group plain estimate gives the same value. Rows below are on the test split (2,795,920 rows, read once, with every model, ranking and stopping point fixed on validation): conversion outcome, adjusted (AIPW) estimates, 95% intervals. Validation is shown for comparison only; the stopping points were chosen on it, so its net values are optimistic.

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

- **Uplift models (validation only; they were not run on test).** Neither beat the conversion model at the top 10%: S-learner minus conversion model is -0.03 extra conversions per 1,000 contacts (-0.32 to 0.26), T-learner -1.58 (-2.20 to -0.97). The rule fixed before the run therefore kept the conversion model. On visit, the secondary outcome, the S-learner gained 3.00 more visits per 1,000 contacts (1.15 to 4.84), but the decision is made on conversion.
- **Cautious rule.** Stopping on the one-sided 95% lower bound instead of the point estimate showed no clear difference: every interval includes zero. At the other 18 costs on the grid the two rules stop at the same group.
- **Stops added after the test run.** On test, going on to 20% is clearly worse than stopping at 10%, while 10% against 5% is inconclusive: the 5-10% group's uplift, 1.72 per 1,000 contacts (0.83 to 2.61), is above the cost of 1 but not clearly. Neither comparison was in the committed plan. Both are stored in the `added_after_test_run` section of `results.json`, computed from the saved group estimates without reading data again. Their intervals are approximate, because they ignore a small covariance between groups.

![Net value on the test split by stopping point at a cost of 1 per 1,000 contacts, with 95% intervals: highest and roughly flat from 5% to 20%, near zero when everyone is contacted.](docs/net_value.png)

## Problem and method

A ranking is not a decision; this project turns uplift scores into a budgeted contact list with a stopping point and measures what it gains. A marketer may contact at most a share B of the population, and each contact has a cost. Rows are ranked by score and grouped by population share (0-1, 1-5, 5-10, 10-20, 20-50 and 50-100%). Contacting proceeds group by group and stops at the first group whose estimated uplift is no longer above the cost, or at the budget.

Cost is an assumed ratio, because the data has none. It is r = c / v, the cost of one contact over the value of one conversion, over 21 values from 0.1 to 10 per 1,000 contacts. Net value is extra conversions minus r times contacts, per member of the population, in units of conversion value. It is not money, and these results are not profit or real business impact: the conversion rates were altered by sampling.

Every estimate is reported both adjusted and plain, because the treatment arms are slightly imbalanced. The adjusted estimate is a doubly robust (AIPW) score from models fitted on the training split; the plain estimate is the difference between arms within each stopping group.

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

Each command below rebuilds one section of `results.json`, which stores every number in this README with its date, commit, dataset hash and hardware. Requirements: Python 3.12 and uv.

```
uv sync --all-groups
uv run python -m uplift_budget.prepare
uv run python -m uplift_budget.baseline
uv run python -m uplift_budget.compare
uv run python -m uplift_budget.decide
uv run python -m uplift_budget.final
uv run python -m uplift_budget.posthoc
```

`prepare` downloads the data (311 MB), checks its SHA-256 and writes Parquet with the split. `baseline`, `compare` and `decide` read only the training and validation splits. `final` refits the frozen models, stops unless it reproduces the saved validation numbers, then reads the test split once; it refuses to run again, or from uncommitted code. `final --rehearse` runs the validation check alone. `posthoc` computes the two comparisons added after the test run from saved results and reads no data.

The simulator needs no data files, because it reads only the saved test results: `uv run streamlit run src/uplift_budget/app.py`. `uv run python -m uplift_budget.simulator` redraws the chart. Checks: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest`; the tests use synthetic data only.

## Design decisions

- **Ranking model: the conversion model.** An uplift model would replace it only if the paired difference at the top 10% had an interval above zero and the other two seeds agreed; this rule was fixed before any uplift model ran, and the simpler model wins ties. All models are LightGBM with bagging, fitted with three seeds so that refitting measures model variance.
- **Main stopping rule: the adjusted point estimate.** It had the smallest shortfall from the best stop in a simulation with known uplift (labelled simulated in `results.json`), and on validation the cautious lower-bound rule never netted more. The cautious rule is kept as a variant, and what it gives up is reported as the price of caution.
- **Group uplift is measured, not taken from the model.** A threshold decision depends on the level of the uplift, and model scores are not calibrated for that.
- **The AIPW estimate is reported everywhere, beside the plain one.** The pooled arms differ slightly on the features (largest absolute standardised mean difference 0.049 against a threshold of 0.01; treatment classifier AUC 0.509), so a plain difference may be biased. Plain estimates over several groups are built within each group and weighted by population share, because pooling groups with different treated shares biases them upward.
- **Intervals come from the row scores in closed form.** The standard error is the standard deviation of the scores over the square root of their count, and paired comparisons are means of row-level differences, so rows chosen by both policies cancel. Both are tested against a row-level bootstrap. They cover evaluation uncertainty given the fitted models, not the noise of fitting them.
- **Conversion is the primary outcome, visit the secondary.** This was fixed before modelling. Conversion is what a campaign aims at, but it is rare (0.29%), so its estimates are noisier.
- **Split 60/20/20, stratified by treatment and conversion, stored once.** Validation chooses the model and the cutoffs, and the test split is read once. A larger validation set would tighten the cutoffs; a larger training set would improve the models.
- **The simulator reads saved results only.** It runs without the dataset, whose licence forbids redistribution, and cannot drift from `results.json`. The cost is that budget and cost are limited to the saved grid (6 budgets, 21 costs).
- **Score ties are broken in a seeded random order.** No tied block crosses the 1, 5 or 10% cutoffs, and 20 tie orders leave every conversion estimate unchanged.
- **Data is streamed.** DuckDB converts the compressed CSV to Parquet with a 4 GB memory limit, and features are stored as float32; the uncompressed CSV is never written to disk.

## Limitations

- No real campaign size, lift or return can be inferred, because conversion and visit rates were altered by non-uniform negative sampling.
- The AIPW estimate corrects only for imbalance that the features can explain.
- The estimates are intention-to-treat effects: treatment means being eligible for targeting, not seeing an ad.
- Nothing can be said about what kind of customer a segment is, because the features are hashed.
- No per-advertiser effect can be estimated, because several advertisers' tests were merged without labels.
- Results apply to this population and its two-week outcome window.
- Small budgets have wide intervals: the top 1% group's uplift on test is 48.8 per 1,000 contacts (37.9 to 59.6).
- Features stored as float32 merge some distinct values of f2 and f10; the effect is expected to be small but has not been measured.
- 18.6% of validation rows have a feature vector also found in train, possibly the same users. They barely enter the top 10% (364 rows) and have almost no uplift, so the absolute gain depends on how many such rows a population holds.
- The data file is likely the corrected v2.1 release, but that is unconfirmed: the Criteo page redirects to Hugging Face, and its erratum could not be read.

## Credits

- Data: Diemert, Betlei, Renaudin, Amini, Gregoir, Rahier. "A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling." arXiv:2111.10106. The dataset is downloaded from its official host and never redistributed. Its licence is stated as CC BY-SA 4.0 in the paper and CC BY-NC-SA 4.0 on the Hugging Face card; this project follows the stricter terms.
- Singh. "A Large-Scale Empirical Comparison of Meta-Learners and Causal Forests for Heterogeneous Treatment Effect Estimation in Marketing Uplift Modeling." arXiv:2604.06123. Prior comparison of meta-learners on this dataset.
- Li. "UpliftBench: Revealing Outcome-Regime and Objective Mismatch in Uplift Evaluation." arXiv:2608.00915. Evidence that ranking metrics can choose poor models for threshold decisions, which motivated measuring group uplift directly for the stopping rule.
- jofavalle, "incremental-targeting" (github.com/jofavalle/incremental-targeting, MIT). On the same data it compares top-K targeting by an S-learner with top-K by a conversion classifier and finds the conversion classifier as good or better, and it reports that propensity-weighted estimates of the average effect are about a quarter lower than the plain difference on visit. Both findings shaped this project's baselines and its choice to report an adjusted estimate everywhere.
- tachyurgy, "uplift-readout" (github.com/tachyurgy/uplift-readout, MIT). Computes a per-row AIPW score from cross-fitted propensity and outcome models and reads segment effects and uplift curves as means of that score. This project uses the same idea for the effect of each budget and stopping group.
- Rahul09-hash, "CausalLift" (github.com/Rahul09-hash/CausalLift, no licence stated). Caps targeting at a budget and stops effect-based policies when the estimated benefit falls below the cost, using point estimates. This project's stopping rules extend that idea with a lower confidence bound.

No code from these works is used.
