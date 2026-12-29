# Development

## File map

- `README.md`: problem, results, architecture, how to run, design decisions, limitations, credits.
- `docs/DEVELOPMENT.md`: this file map and the work log.
- `pyproject.toml`: project metadata and the ruff, mypy and pytest settings.
- `uv.lock`: exact versions of all dependencies.
- `.python-version`: Python version used by uv.
- `.gitignore`: keeps the environment, caches, data and generated outputs out of git.
- `.github/workflows/ci.yml`: runs ruff, mypy and pytest on every push and pull request.
- `results.json`: every reported number, with date, commit, dataset hash and hardware.
- `src/uplift_budget/config.py`: paths, data URL and hash, seed, split fractions, stopping groups, budgets, the cost grid, balance thresholds and the synthetic check settings.
- `src/uplift_budget/data.py`: download with hash check, CSV to Parquet, seeded stratified split and sample.
- `src/uplift_budget/checks.py`: structural checks, standardised mean differences and the treatment classifier AUC.
- `src/uplift_budget/rates.py`: per-arm outcome rates, uplift intervals and the precision table.
- `src/uplift_budget/prepare.py`: runs the data milestone end to end and writes its section of `results.json`.
- `src/uplift_budget/record.py`: date, commit and hardware for each run, and writing a section of `results.json`.
- `src/uplift_budget/models.py`: LightGBM fitting with early stopping, per-arm outcome models, the S-learner and the clipped propensity.
- `src/uplift_budget/evaluate.py`: AIPW, plain and within-group plain row scores, the split of the pooled plain estimate, rankings with seeded tie-breaking, budget and group estimates, gain terms, paired differences, the Qini coefficient.
- `src/uplift_budget/baseline.py`: fits the models on train, evaluates random targeting and the conversion model on validation, and writes its section of `results.json`.
- `src/uplift_budget/compare.py`: adds the S-learner and T-learner to the baseline fit, applies the decision rule, and writes the `uplift_models` section of `results.json`.
- `src/uplift_budget/decide.py`: the three stopping rules with adjusted and plain estimates, their stopping points, net values and gain shares over budgets and costs on validation, the split of the pooled plain estimate, the synthetic check against known uplift, and the `decision` section of `results.json`.
- `src/uplift_budget/final.py`: the test plan as one command: refits the frozen models, re-evaluates validation with the saved stopping points and stops unless it reproduces the saved numbers, then reads the test split once and writes the `final` section of `results.json`.
- `tests/conftest.py`: synthetic Criteo-shaped rows and writers for CSV and Parquet.
- `tests/test_data.py`, `tests/test_checks.py`, `tests/test_rates.py`, `tests/test_evaluate.py`, `tests/test_models.py`, `tests/test_compare.py`, `tests/test_decide.py`, `tests/test_final.py`: tests on synthetic data; CI never downloads the dataset.

## Work log

### 2026-12-28: Repository created

- **What changed:** README with the problem, design decisions and limitations; tooling configuration for uv, ruff, mypy, pytest and CI. No source code yet.
- **Why:** The spec was approved. Decisions recorded in the README: conversion as the primary outcome and visit as secondary; a 60/20/20 split, with tuning on a slice of the training split; stopping groups at 0-1, 1-5, 5-10, 10-20, 20-50 and 50-100% of the population; a paired Poisson bootstrap on membership cells; balance judged by effect size.
- **Metric before and after:** none yet.
- **Known gap:** CI fails until the first milestone adds the package and tests.

### 2026-12-28: Data preparation and checks

- **What changed:** Download with SHA-256 check against the hash Hugging Face publishes; streamed conversion to Parquet with float32 features and a row id taken from file position; a seeded 60/20/20 split stratified by treatment and conversion; a 10% sample stratified by split, treatment and conversion; structural checks, balance checks, per-arm rates and the precision table. 18 tests on synthetic data.
- **Why:** Every later step depends on a fixed, verified split and on knowing how precise group-level uplift can be before modelling.
- **Result:** 13,979,592 rows, hash matches, no structural failures. Conversion 0.309% treated vs 0.194% control (uplift 0.115 points); visit 4.86% vs 3.81%. Outcome rates are not computed on the test split.
- **Open issue, balance:** the largest absolute standardised mean difference is 0.049 (f3), above the 0.01 threshold, and the treatment classifier AUC is 0.509 (95% CI 0.508 to 0.510), below 0.51 but clearly above 0.5. The propensity-weighted sensitivity check is therefore required.
- **Open issue, float32:** casting to float32 merges distinct values of f2 (2,051,900 to 808,663) and f10 (517,372 to 483,634); rows sharing a feature vector rise from 2,811,714 to 3,560,505.
- **Decision:** the propensity-weighted estimate is reported next to the plain difference for every result. The README no longer claims the plain difference is unbiased; the question is whether the targeting decision holds after correcting for imbalance. The cost-ratio range, the 1% group and float32 storage are kept; float32 is listed as a limitation.
- **Metric before and after:** none; no model yet.

### 2026-12-29: Evaluation and baselines

- **What changed:** Propensity and per-arm outcome models (LightGBM with bagging, early-stopped on a 10% slice of train) are fitted on the training split only, with seeds 2026, 2027 and 2028, and each validation row gets an AIPW score. The uplift of any budget or stopping group is the mean score of its rows, with the standard error of those scores; paired comparisons and the share of total gain use row-level contributions. The plain difference, and the interval of the gap between the two, is reported beside every adjusted estimate. Random targeting and the conversion model were evaluated on validation, with sensitivity checks over model seeds, tie orders and rows whose features appear in train. Run-record helpers moved from `prepare.py` to `record.py` so both drivers share them.
- **Why:** The arms are imbalanced on the features, so the plain difference may be biased. The AIPW score corrects for imbalance the features explain and makes intervals, paired comparisons and gain shares closed-form, so the planned Poisson bootstrap on binned counts was dropped. Tests check the analytic standard errors against a row-level bootstrap (within 3% in the test case) and check that, on synthetic data with known uplift and imbalance, the plain estimate is biased while the AIPW estimate recovers the truth. The first version of the paired difference used uncentred scores; it overstated the standard error when the two sets had different means and did not match the bootstrap, so the scores are now centred within each set.
- **Result (validation, seed 2026):** Average uplift on conversion is 0.98 per 1,000 adjusted against 1.15 plain; on visit, 7.24 against 10.13. The conversion model's top 10% gains 8.76 incremental conversions per 1,000 contacts (95% CI 7.39 to 10.13; plain 8.33) and captures 0.89 of the total gain (0.84 to 0.94); its top 1% gains 38.3 (27.8 to 48.9; plain 30.5). Random targeting gains about 1. Beyond 20% of the ranking, each stopping group's one-sided lower bound on conversion is near or below zero.
- **Top 1% gap:** AIPW minus plain is 7.8 per 1,000 (3.6 to 12.0). The group's propensity runs from 0.80 to 0.98, against 0.845 to 0.895 for the middle 98% of all rows, and its controls have higher predicted baseline conversion than its treated rows (12.1% against 11.5%), which pulls the plain estimate down. The largest scores are five converted controls with propensity near 0.9; they pull the AIPW estimate down, so the gap is not driven by extreme weights.
- **Precision, recomputed:** Outcome rates in the top groups are far above average (top 1%: 16% treated conversion), so measured standard errors exceed the plan: 5.4 per 1,000 in the top 1% against 0.77 planned. The uplift there is larger still, 7 standard errors from zero against 1.5 planned.
- **Seeds:** Before bagging, LightGBM was deterministic without subsampling, so a seed changed only the early-stopping slice. With bagging, the top-10% estimate is 8.72 to 8.76 over three seeds (8.82 before bagging), and the top 1% is 38.3 to 41.7.
- **Ties:** 2,284,638 validation rows share a conversion-model score, almost all in the low tail. No tied block crosses the 1, 5 or 10% cutoffs; at 20%, 325 tied rows straddle the cutoff. Over 20 tie orders no conversion estimate moves.
- **Seen in train:** 518,768 validation rows (18.6%) have a feature vector found in train. Re-ranking only the other rows moved the top-10% estimate from 8.76 to 10.22, which failed a gate of 0.7 per 1,000. The gate was wrong: the top 10% of a re-ranked subset is a different, smaller slice of the population, and the seen rows have almost no uplift (0.07 per 1,000 against 1.19), so removing them raises every absolute estimate. The direct check keeps the original top-10% cutoff: only 364 seen rows fall inside it, with uplift 5.0 (-4.3 to 14.3) against 8.8 (7.4 to 10.1) for the rest, so repeated rows do not inflate the result.
- **Metric before and after:** none before; the numbers above are the first baseline.

### 2026-12-29: S-learner and T-learner

- **Decision rule, fixed before any uplift model was run:**
  - Main comparison: AIPW uplift at the top 10% on validation, for conversion, all rows, seed 2026.
  - An uplift model replaces the conversion model only if the 95% interval of the paired difference (uplift model minus conversion model) is above zero, and the other two seeds agree in direction. Otherwise the conversion model is kept, because it is simpler.
  - Every model uses the same training split, early-stopping slice fraction, bagging settings and seeds. No tuning until an uplift model wins. The test split stays unread.
- **What changed:** An S-learner (one LightGBM conversion model with treatment as a feature, uplift = prediction with treatment 1 minus with treatment 0) and a T-learner (the per-arm conversion models already fitted for the AIPW score, uplift = mu1 - mu0). Both rank on conversion and, like the conversion model, are evaluated on both outcomes, so visit shows what the conversion decision does to the secondary outcome. Added a Qini coefficient: the mean, over 100 evenly spaced budgets, of the gain per member of the population from the top share minus the gain from the same share at random, built from the same row contributions as the gain share, so it has a closed-form interval and a paired difference. An overlap check: how many rows the conversion model's and the S-learner's top 10% share, and the uplift of the rows only one of them picks. `outcome_results` now takes the policy pairs to compare. 6 new tests: Qini against its direct formula and a row-level bootstrap (within 15%), Qini positive for the true uplift order and near zero for a random one, the S-learner recovering a known uplift, and the overlap splitting the gap between two budgets into the rows that differ.
- **Why:** The brief asks whether ranking by uplift beats ranking by likely buyers. The T-learner sharing its models with the AIPW score could only favour the T-learner, because its ranking is the model term of the score.
- **Result (validation, conversion, AIPW, per 1,000 contacts, seed 2026):**
  - Decision: neither uplift model replaces the conversion model. S-learner minus conversion model at the top 10%: -0.03 (-0.32 to 0.26); seeds 2027 and 2028: -0.04 and -0.27. T-learner: -1.58 (-2.20 to -0.97); seeds 2027 and 2028: -1.24 and -1.44.
  - Top 10%: conversion model 8.76 (7.39 to 10.13), S-learner 8.73 (7.37 to 10.08), T-learner 7.18 (5.93 to 8.43). The T-learner is below the conversion model at every budget from 5% to 50%, with intervals below zero. The S-learner is within 0.5 of it from 5% to 100%; at the top 1% it is 3.39 higher (-1.52 to 8.30).
  - Share of total gain at the top 10%: 0.89, 0.89 and 0.73.
  - Qini: conversion model 0.45 (0.38 to 0.52), S-learner 0.44 (0.38 to 0.51), T-learner 0.30 (0.24 to 0.37), random 0.00. Paired: S-learner -0.01 (-0.02 to 0.01), T-learner -0.14 (-0.20 to -0.09).
  - Plain estimates point the same way at every budget.
  - Visit (secondary): the S-learner is above the conversion model at the top 10%, 3.00 (1.15 to 4.84), and at the top 1% and 5%; the T-learner is above at the top 1% and below from 20%. Visit Qini differences are not significant for the S-learner and negative for the T-learner. The rule is on conversion, so this does not change the decision.
  - Ties: 2.25 million validation rows share an S-learner score and 2.19 million a T-learner score, almost all in the low tail. None straddles the 1, 5 or 10% cutoffs; 35,062 tied T-learner rows straddle the 50% cutoff. Over 20 tie orders no estimate moves by more than 0.01.
  - Seeds: top-10% conversion over seeds 2026 to 2028 is 8.45 to 8.73 for the S-learner and 7.18 to 7.52 for the T-learner.
  - The conversion-model estimates match the baseline section exactly, so the refit is deterministic.
  - Overlap: the S-learner's and the conversion model's top 10% share 238,781 of 279,592 rows (85.4%); 40,811 rows are picked by only one. On conversion, those rows have similar uplift: 1.24 per 1,000 (0.28 to 2.21) for the S-learner's, 1.47 (-0.25 to 3.19) for the conversion model's, a difference of -0.22 (-2.20 to 1.75). On visit they differ: 26.45 (19.74 to 33.17) against 5.93 (-4.80 to 16.65), a difference of 20.52 (7.87 to 33.17). The conversion model's extra rows visit often in both arms (27.8% treated, 27.3% control), so the ad changes little; this is where the S-learner's visit gain at the top 10% comes from.
- **Decision:** Keep the conversion model. No tuning, because no uplift model won.
- **Likely cause of the T-learner's deficit, not tested:** control conversions are scarce (2,437 in train), so the control model, and the difference of two models, may be too noisy to rank by.
- **Metric before and after:** top-10% conversion uplift 8.76 (conversion model) before; 8.76 after, unchanged.

### 2026-12-29: Budget decision

- **What changed:** `decide.py` turns the conversion model's ranking (frozen: seed 2026, refitted on train, identical to the baseline fit) into a contact list. Rows are contacted stopping group by stopping group (0-1, 1-5, 5-10, 10-20, 20-50, 50-100%) and a rule stops at the first group that fails it, or at the budget. Rules: spend the full budget; stop when the group's point estimate is at or below the cost ratio r; stop when its one-sided 95% lower bound is at or below r. The point and lower-bound rules run with the AIPW (adjusted) and the plain group estimates, over budgets of 1, 5, 10, 20, 50 and 100% and 21 cost ratios log-spaced from 0.1 to 10 per 1,000 (ten per decade). Net value is incremental conversions minus contact cost, per member of the population, in units of conversion value, judged with both estimators. The plain judge, and the plain share of gain, are built from within-group plain estimates weighted by population share; the pooled plain estimate is kept only to show its bias. The cutoffs are chosen on validation, so every validation net value is optimistic. A synthetic check, labelled simulated, measures each rule's shortfall from the best stopping point under the known true uplift. 13 new tests.
- **Why:** A ranking does not say where to stop. The lower-bound rule was meant to contact only where the gain is reliably above cost, and the adjusted estimate was meant to correct for the imbalance between arms.
- **Result (validation, conversion, per 1,000):**
  - The group estimates match the baseline exactly. AIPW / plain: 38.3 / 30.5, 9.33 / 8.90, 2.39 / 2.38, 0.656 / 0.653, 0.104 / 0.103, 0.020 / 0.020. One-sided lower bounds: 29.5 / 20.7, 7.73 / 7.25, 1.70 / 1.69, 0.339 / 0.334, 0.017 / 0.016, -0.010 / -0.010.
  - Adjusted and plain never disagree on where a rule stops, at any budget or cost on the grid. They differ much only in the top 1%, where no grid cost falls between the two estimates.
  - Point rule, budget 100%: 50% at r = 0.1, 20% up to 0.63, 10% up to 2.0, 5% up to 7.9, 1% at 10. Lower-bound rule: 20% up to 0.32, 10% up to 1.6, 5% up to 6.3, 1% from 7.9. The two disagree at r = 0.1, 0.40 to 0.63, 2.0 and 7.9, and agree at 0.32, 1.0 and 3.2.
  - **Pooled plain bias.** Over all rows the pooled plain estimate is 1.151 (1.000 to 1.302) against 0.983 (0.836 to 1.129) adjusted. It splits exactly into a within-group part, 0.887 (0.731 to 1.043), and a between-group part, 0.264 (0.219 to 0.309). The treated share is 86.7% and 86.8% in the top two groups, which convert most, against 84.8% in the bottom half, so pooling the groups lifts the treated mean. The between-group part exceeds the whole pooled-minus-adjusted gap (0.168), so mixing score groups explains the upward bias. The within-group estimate sits 0.096 below the adjusted one (-0.140 to -0.052); 0.078 of that is the top 1%, whose imbalance runs the other way (see Evaluation and baselines). At the top 10% and 20% the between-group parts are 0.52 (0.11 to 0.94) and 0.70 (0.49 to 0.92). Six groups are coarse, so some mixing remains inside each group.
  - Share of total gain at the top 20%: 0.958 (0.922 to 0.993) adjusted, 0.954 (0.914 to 0.993) within-group plain, 0.857 (0.820 to 0.894) pooled plain. At the top 10%: 0.891, 0.880 and 0.724.
  - Net value, budget 100%, optimistic. Adjusted point rule minus contacting everyone: 0.040 (0.022 to 0.058) at r = 0.1, 0.79 (0.74 to 0.85) at 1.0, 2.78 (2.71 to 2.84) at 3.2; contacting everyone is negative from r = 1.0 (-0.017). Lower-bound rule minus point rule, adjusted judge: -0.001 (-0.032 to 0.030) at 0.1, -0.015 (-0.053 to 0.022) at 0.50, -0.020 (-0.061 to 0.021) at 2.0, -0.055 (-0.132 to 0.021) at 7.9. With the within-group plain judge every difference is within 0.02 of the adjusted one; the earlier pooled plain judge had shown the lower-bound rule clearly worse, by 0.08 to 0.10 at r = 0.1, 0.50 and 2.0, which was pooling bias.
- **Result (synthetic, simulated, 400,000 rows per split, 10 seeds, mean shortfall from the best stopping point over all budgets and costs, per 1,000):**
  - Balanced arms: full budget 0.266, point adjusted 0.033, point plain 0.034, lower-bound adjusted 0.169, lower-bound plain 0.165. Adjusted and plain stop at the same group in at least 1,249 of 1,260 cells.
  - Confounded arms (the plain group estimates sit 0.6 to 2.3 per 1,000 above the truth, averaged over seeds): point adjusted 0.034, point plain 0.038 (adjusted closer in 6 of 10 seeds); lower-bound adjusted 0.166, lower-bound plain 0.032 (plain closer in all 10 seeds).
  - The adjusted estimate brings the point rule slightly closer to the best net value and the lower-bound rule further from it. The lower-bound rule stops too early by design, and the plain estimate's upward bias happens to cancel that caution. The simulated confounding is far stronger than on validation.
- **Decision, made on validation:** the main policy is the adjusted point-estimate rule. It has the smallest shortfall in the synthetic check, and on validation the lower-bound rule never nets more. The lower-bound rule is kept as a cautious variant, and its cost is reported as the price of caution.
- **Metric before and after:** none before; validation net values above are the first, and optimistic.

## Test plan

Fixed on 2026-12-29, before the test split is read. The test split is read once, by one run, and nothing is tuned or re-chosen afterwards.

- **Models and ranking:** the propensity and per-arm outcome models refitted on train with seed 2026 (the fit is deterministic). The conversion model ranks the test rows; random targeting uses the same seeded stream as the baseline. AIPW scores on test come from the same train-fitted models.
- **Cutoffs:** the stopping points chosen on validation (`decision.validation.stops` in `results.json`), applied as population shares of the test ranking. Nothing is re-chosen on test, so the test intervals are honest for these cutoffs.
- **Estimators:** every result is reported with the adjusted (AIPW) estimate and the within-group plain estimate, weighted by population share over each policy's own stopping groups, with 95% intervals. The pooled plain estimate is reported only to show its bias.
- **Main result:** net value of the adjusted point-estimate rule minus contacting everyone, at budget 100% and r = 1 per 1,000, adjusted judge. Success means the 95% interval is above zero.
- **Secondary results:**
  1. Uplift of the conversion model's top 10% and top 20%, and the paired difference against random targeting at the same budget.
  2. Share of total gain captured by the top 20%.
  3. Price of caution: net value of the adjusted lower-bound rule minus the adjusted point rule, at budget 100%, at r = 0.50, 2.0 and 7.9 per 1,000 (grid points 10^-3.3, 10^-2.7 and 10^-2.1), where the two rules stop at different groups on validation. At every other grid cost they stop at the same group, so the difference is zero by construction. The three costs are reported separately, without a multiplicity correction.
- **Full grid:** net value of every rule at every budget and cost, and both differences at every budget and cost.
