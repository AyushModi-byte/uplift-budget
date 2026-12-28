"""Download the data, build the split and sample, run the checks and write results.json.

Run with: uv run python -m uplift_budget.prepare
"""

import itertools
import json
import os
import platform
import subprocess
from datetime import date
from typing import Any

import duckdb

from uplift_budget import checks, config, data, rates


def git_commit() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def hardware() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
    }


def stopping_shares() -> list[float]:
    """Sizes of the cumulative budgets and of the single stopping groups."""
    edges = config.GROUP_EDGES
    widths = [round(b - a, 6) for a, b in itertools.pairwise(edges)]
    return sorted(set(edges[1:]) | set(widths))


def run_checks(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    full, sample = config.FULL_PARQUET, config.SAMPLE_PARQUET
    structure = checks.structural_checks(con, full)
    if structure["rows"] != config.EXPECTED_ROWS:
        structure["failures"].append("row_count")
    sample_structure = checks.structural_checks(con, sample)
    sha256 = data.file_sha256(config.RAW_CSV)

    # Trained on the sample's training rows, scored on the full validation split.
    train_x, train_t = checks.load_features(con, sample, ["train"])
    valid_x, valid_t = checks.load_features(con, full, ["validation"])
    classifier = checks.treatment_classifier_auc(train_x, train_t, valid_x, valid_t)
    smd = checks.standardized_mean_differences(con, full)
    max_abs_smd = max(abs(v) for v in smd.values())

    # Outcome rates are not reported for the test split, which is used once at the end.
    rates_by_scope = {
        "train_and_validation": rates.arm_rates(con, full, ["train", "validation"]),
        "train": rates.arm_rates(con, full, ["train"]),
        "validation": rates.arm_rates(con, full, ["validation"]),
    }
    eval_rows = {
        "validation": structure["split_rows"]["validation"],
        "sample_validation": sample_structure["split_rows"]["validation"],
    }
    return {
        "date": date.today().isoformat(),
        **git_commit(),
        "hardware": hardware(),
        "dataset": {
            "name": "Criteo Uplift v2.1",
            "url": config.DATA_URL,
            "sha256": sha256,
            "sha256_matches_published": sha256 == config.DATA_SHA256,
            "rows": structure["rows"],
            "expected_rows": config.EXPECTED_ROWS,
        },
        "seed": config.SEED,
        "structure": structure,
        "sample_structure": sample_structure,
        "balance": {
            "treatment_share_by_split": checks.treatment_share_by_split(con, full),
            "standardized_mean_differences": smd,
            "max_abs_smd": max_abs_smd,
            "treatment_classifier": classifier,
            "sensitivity_check_needed": classifier["auc"] > config.MAX_TREATMENT_AUC
            or max_abs_smd > config.MAX_ABS_SMD,
        },
        "rates": rates_by_scope,
        # Rates from the training split, so that planning does not use validation outcomes.
        "precision": rates.precision_table(rates_by_scope["train"], eval_rows, stopping_shares()),
    }


def write_results(section: str, values: dict[str, Any]) -> None:
    results = json.loads(config.RESULTS_PATH.read_text()) if config.RESULTS_PATH.exists() else {}
    results[section] = values
    config.RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")


def main() -> None:
    data.download(config.DATA_URL, config.RAW_CSV, config.DATA_SHA256)
    data.build_dataset(config.RAW_CSV, config.FULL_PARQUET, config.SAMPLE_PARQUET)
    con = data.connect()
    try:
        results = run_checks(con)
    finally:
        con.close()
    write_results("data_preparation", results)
    failures = results["structure"]["failures"] + results["sample_structure"]["failures"]
    if failures:
        raise SystemExit(f"Structural checks failed: {failures}")


if __name__ == "__main__":
    main()
