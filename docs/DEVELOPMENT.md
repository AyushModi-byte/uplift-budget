# Development

## File map

- `README.md`: problem, results, architecture, how to run, design decisions, limitations, credits.
- `docs/DEVELOPMENT.md`: this file map and the work log.
- `pyproject.toml`: project metadata and the ruff, mypy and pytest settings.
- `uv.lock`: exact versions of all dependencies.
- `.python-version`: Python version used by uv.
- `.gitignore`: keeps the environment, caches, data and generated outputs out of git.
- `.github/workflows/ci.yml`: runs ruff, mypy and pytest on every push and pull request.

## Work log

### 2026-12-28: Repository created

- **What changed:** README with the problem, design decisions and limitations; tooling configuration for uv, ruff, mypy, pytest and CI. No source code yet.
- **Why:** The spec was approved. Decisions recorded in the README: conversion as the primary outcome and visit as secondary; a 60/20/20 split, with tuning on a slice of the training split; stopping groups at 0-1, 1-5, 5-10, 10-20, 20-50 and 50-100% of the population; a paired Poisson bootstrap on membership cells; balance judged by effect size.
- **Metric before and after:** none yet.
- **Known gap:** CI fails until the first milestone adds the package and tests.
