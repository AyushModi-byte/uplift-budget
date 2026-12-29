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
- `src/uplift_budget/config.py`: paths, data URL and hash, seed, split fractions, stopping groups and balance thresholds.
- `src/uplift_budget/data.py`: download with hash check, CSV to Parquet, seeded stratified split and sample.
- `src/uplift_budget/checks.py`: structural checks, standardised mean differences and the treatment classifier AUC.
- `src/uplift_budget/rates.py`: per-arm outcome rates, uplift intervals and the precision table.
- `src/uplift_budget/prepare.py`: runs the data milestone end to end and writes its section of `results.json`.
- `src/uplift_budget/record.py`: date, commit and hardware for each run, and writing a section of `results.json`.
- `src/uplift_budget/models.py`: LightGBM fitting with early stopping, per-arm outcome models and the clipped propensity.
- `src/uplift_budget/evaluate.py`: AIPW and plain row scores, rankings with seeded tie-breaking, budget and group estimates, paired differences.
- `src/uplift_budget/baseline.py`: fits the models on train, evaluates random targeting and the conversion model on validation, and writes its section of `results.json`.
- `tests/conftest.py`: synthetic Criteo-shaped rows and writers for CSV and Parquet.
- `tests/test_data.py`, `tests/test_checks.py`, `tests/test_rates.py`, `tests/test_evaluate.py`: tests on synthetic data; CI never downloads the dataset.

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
