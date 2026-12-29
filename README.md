# uplift-budget

[![CI](https://github.com/AyushModi-byte/uplift-budget/actions/workflows/ci.yml/badge.svg)](https://github.com/AyushModi-byte/uplift-budget/actions/workflows/ci.yml)

**If one conversion is worth 1,000 contacts, the policy contacts only the top 10%. On 2.8M held-out ad-test records, this beat contacting everyone by 0.79 net conversions per 1,000 people.**

![Budget simulator: with a 100% budget, raising the assumed contact cost from 1 to 3.2 and then 10 moves the stopping point from the top 10% to 5% and 1%; lowering it to 0.5 and 0.1 moves it to 20% and 50%. Contacts, extra conversions and net value update with 95% intervals.](docs/demo.gif)

The budget simulator reading the saved test results: a higher contact cost stops earlier, a lower one stops later.

- The top 10% gave 9.42 extra conversions per 1,000 contacts on test, 8.27 more than random targeting at the same budget (6.94 to 9.61).
- The top 20% captured 95% of all extra conversions on test.
- On validation, the simple conversion model was indistinguishable from the S-learner and beat the T-learner at ranking by uplift.
- On validation, the plain difference over all records was 17% above the adjusted estimate, 1.151 against 0.983 extra conversions per 1,000 people, because the treated share differs between score groups.

## Results

The planned main result holds on test: its interval is above zero, and the within-group plain estimate gives the same value. The test column covers the held-out split (2,795,920 records, read once, with every model, ranking and stopping point fixed on validation): conversion outcome, adjusted (AIPW) estimates, 95% intervals. Validation is shown for comparison only; the stopping points were chosen on it, so its net values are optimistic.

| Result | Test | Validation |
|---|---|---|
| Main rule minus contacting everyone, net value per 1,000 people, budget 100%, cost 1 per 1,000 | 0.789 (0.737 to 0.841) | 0.793 (0.741 to 0.845) |
| Contacting everyone, net value per 1,000 people, cost 1 per 1,000 | 0.053 (-0.096 to 0.203) | -0.017 (-0.164 to 0.129) |
| Top 10% by conversion model, extra conversions per 1,000 contacts | 9.42 (8.02 to 10.82) | 8.76 (7.39 to 10.13) |
| Top 10%, minus random targeting at the same budget | 8.27 (6.94 to 9.61) | 7.68 (6.37 to 9.00) |
| Share of all extra conversions captured by the top 20% | 0.948 (0.915 to 0.980) | 0.958 (0.922 to 0.993) |
| Added after the test run: stop at 10% minus stop at 5%, per 1,000 people, cost 1, approximate interval | 0.036 (-0.009 to 0.080) | 0.069 (0.028 to 0.110) |
| Added after the test run: budget at which the share of all extra conversions first reaches 80%, on the saved budget grid | between 1% and 5% | between 5% and 10% |
| Added after the test run: share of all extra conversions captured by the top 5% | 0.813 (0.755 to 0.871) | 0.770 (0.709 to 0.830) |

- **Most of the gain comes from stopping early.** At cost 1, contacting everyone is close to break-even on test, so the main result is mostly the value of stopping at 10% rather than of avoiding a loss.
- **Neither uplift model met the rule fixed before they ran, so they were not run on test.** At the top 10% on validation, S-learner minus conversion model is -0.03 extra conversions per 1,000 contacts (-0.32 to 0.26) and T-learner -1.58 (-2.20 to -0.97). On visit, the secondary outcome, the S-learner gained 3.00 more visits per 1,000 contacts (1.15 to 4.84), but the decision is made on conversion.
- **10% is a reasonable stop, not a proven optimum.** Net value is roughly flat from 5% to 20%: on test, 10% against 5% is inconclusive, and the cautious stopping rule made no clear difference at the three planned costs. The two rules stop at different groups at 6 of the 21 costs (0.1, 0.40, 0.50, 0.63, 2.0 and 7.9 per 1,000); the test plan compared them at 0.50, 2.0 and 7.9, and every interval includes zero.
- **Comparisons with the neighbouring stops were added after the test run.** On test, going on to 20% is clearly worse than stopping at 10%, by 0.044 (0.006 to 0.082), while the 5-10% group's uplift, 1.72 per 1,000 contacts (0.83 to 2.61), is above the cost of 1 but not clearly. Both come from saved group estimates, without reading data again, and are stored in the `added_after_test_run` section of `results.json`; their intervals are approximate, because they ignore a small covariance between groups. The budget that reaches 80% of the gain is read from the same saved gain shares; on test the top 5% interval includes 0.80, so 80% is reached by 5% on the adjusted point estimate only; the within-group plain share there is 0.792.

![Net value on the test split by stopping point at a cost of 1 per 1,000 contacts, with 95% intervals: highest and roughly flat from 5% to 20%, near zero when everyone is contacted.](docs/net_value.png)

## Problem and method

A ranking is not a decision; this project turns uplift scores into a budgeted contact list with a stopping point and measures what it gains. A marketer may contact at most a share B of the population, and each contact has a cost. Records are ranked by score and grouped by population share (0-1, 1-5, 5-10, 10-20, 20-50 and 50-100%). Contacting proceeds group by group and stops at the first group whose estimated uplift is no longer above the cost, or at the budget.

Cost is an assumed ratio, because the data has none. It is r = c / v, the cost of one contact over the value of one conversion, over 21 values from 0.1 to 10 per 1,000 contacts. Net value is extra conversions minus r times contacts, per member of the population, in units of conversion value. It is not money, and these results are not profit or real business impact: the conversion rates were altered by sampling.

```
Criteo csv.gz
  -> DuckDB, streamed      -> Parquet with a fixed split column (train 60 / validation 20 / test 20)
  -> balance checks        -> treatment share, standardised mean differences, treatment classifier AUC
  -> models (LightGBM)     -> propensity and per-arm outcome models on train; ranking models
  -> AIPW score per record -> on validation and test, from models fitted on train only
  -> evaluation            -> uplift of any chosen records = mean score; standard errors from the scores
  -> decision              -> stopping groups, three stopping rules, cost-ratio grid
  -> selection on validation, one run on test
  -> results.json          -> Streamlit budget simulator and README chart
```

## How to run

Each command below writes one section of `results.json`, which stores every number in this README with its date, commit, dataset hash and hardware. All but `final` can be rerun to rebuild their section; `final` read the test split once and refuses to run again. Requirements: Python 3.12 and uv.

```
uv sync --all-groups
uv run python -m uplift_budget.prepare
uv run python -m uplift_budget.baseline
uv run python -m uplift_budget.compare
uv run python -m uplift_budget.decide
uv run python -m uplift_budget.final
uv run python -m uplift_budget.posthoc
```

`prepare` downloads the data (311 MB), checks its SHA-256 and writes Parquet with the split. `baseline`, `compare` and `decide` read only the training and validation splits. `final` refits the frozen models, stops unless it reproduces the saved validation numbers, then reads the test split once; it refuses to run again, or from uncommitted code. `final --rehearse` runs the validation check alone. `posthoc` computes the results added after the test run from saved results and reads no data.

The simulator needs no data files, because it reads only the saved test results: `uv run streamlit run src/uplift_budget/app.py`. `uv run python -m uplift_budget.simulator` redraws the chart. Checks: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest`; the tests use synthetic data only.

## Design decisions

- **Ranking model: the conversion model.** An uplift model would replace it only if its paired gain at the top 10% had an interval above zero and two more seeds agreed, a rule fixed before any uplift model ran. Neither did, so the simpler model was kept; all models are LightGBM with bagging, fitted with three seeds.
- **Stopping rule: stop when the adjusted point estimate is at or below the cost.** In a simulation with known uplift (labelled simulated in `results.json`) it came closest to the best stop among the adjusted rules, although with confounded arms the plain lower-bound rule was slightly closer (0.032 against 0.034 per 1,000). On validation the cautious lower-bound rule never netted more, so it is kept as a variant whose cost is reported as the price of caution.
- **AIPW estimates everywhere, beside a plain one.** The arms differ slightly on the features (largest absolute standardised mean difference 0.049 against a threshold of 0.01; treatment classifier AUC 0.509), so a plain difference may be biased. Plain estimates over several groups are built within each group and weighted by population share, because pooling groups with different treated shares biases them upward.
- **Intervals in closed form from the record scores.** The standard error is the standard deviation of the scores over the square root of their count, and paired comparisons are means of record-level differences, so records chosen by both policies cancel; both are tested against a bootstrap. They cover evaluation uncertainty given the fitted models, not the noise of fitting them.
- **The simulator reads saved results only.** It runs without the dataset, whose licence forbids redistribution, and cannot drift from `results.json`. The cost is that budget and cost are limited to the saved grid (6 budgets, 21 costs).

Other decisions, such as the outcome choice, the split, tie-breaking and streaming, are in `docs/DEVELOPMENT.md`.

## Limitations

- No real campaign size, lift or return can be inferred, because conversion and visit rates were altered by non-uniform negative sampling.
- The AIPW estimate corrects only for imbalance that the features can explain.
- The estimates are intention-to-treat effects: treatment means being eligible for targeting, not seeing an ad.
- Results apply to this population and its two-week window, and hashed features and merged, unlabelled advertisers mean no segment or advertiser can be described.
- Small budgets have wide intervals: the top 1% group's uplift on test is 48.8 per 1,000 contacts (37.9 to 59.6).
- 18.6% of validation records share a feature vector with a training record, possibly the same people; they barely enter the top 10% (364 records) and have almost no uplift.

## Credits

- Data: Diemert, Betlei, Renaudin, Amini, Gregoir, Rahier, "A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling", arXiv:2111.10106; licence CC BY-SA 4.0 in the paper and CC BY-NC-SA 4.0 on the Hugging Face card, and the stricter terms are followed.
- Singh, "A Large-Scale Empirical Comparison of Meta-Learners and Causal Forests for Heterogeneous Treatment Effect Estimation in Marketing Uplift Modeling", arXiv:2604.06123: prior meta-learner comparison on this dataset.
- Li, "UpliftBench: Revealing Outcome-Regime and Objective Mismatch in Uplift Evaluation", arXiv:2608.00915: ranking metrics can pick poor models for threshold decisions, so group uplift is measured directly here.
- jofavalle, "incremental-targeting" (github.com/jofavalle/incremental-targeting, MIT): found a conversion classifier as good as an S-learner for top-K targeting, which shaped the baselines.
- tachyurgy, "uplift-readout" (github.com/tachyurgy/uplift-readout, MIT): reads segment effects as means of a per-record AIPW score, the idea used here for each budget and stopping group.
- Rahul09-hash, "CausalLift" (github.com/Rahul09-hash/CausalLift, no licence stated): stops targeting when the estimated benefit falls below cost; the stopping rules here add a lower confidence bound.

No code from these works is used.

## Licence

The code is under the MIT licence in `LICENSE`. The data is not covered by it: it has its own licence, given under Credits, and is downloaded from its official host, never redistributed.
