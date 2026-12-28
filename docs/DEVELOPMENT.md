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
- `tests/conftest.py`: synthetic Criteo-shaped rows and writers for CSV and Parquet.
- `tests/test_data.py`, `tests/test_checks.py`, `tests/test_rates.py`: tests on synthetic data; CI never downloads the dataset.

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
