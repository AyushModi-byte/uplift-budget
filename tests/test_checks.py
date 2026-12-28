from pathlib import Path

import duckdb
import numpy as np
from conftest import synthetic_columns, write_parquet

from uplift_budget import checks


def test_clean_data_has_no_structural_failures(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    write_parquet(path, synthetic_columns(1000))
    result = checks.structural_checks(duckdb.connect(), path)
    assert result["rows"] == 1000
    assert result["failures"] == []
    assert result["split_rows"] == {"train": 600, "validation": 200, "test": 200}


def test_structural_checks_count_each_broken_invariant(tmp_path: Path) -> None:
    columns = synthetic_columns(1000)
    control = np.flatnonzero(columns["treatment"] == 0)
    columns["exposure"][control[:3]] = 1
    columns["visit"][:2], columns["conversion"][:2] = 0, 1
    columns["treatment"][10] = 2
    columns["f3"][20] = np.nan
    path = tmp_path / "rows.parquet"
    write_parquet(path, columns)

    result = checks.structural_checks(duckdb.connect(), path)

    violations = result["violations"]
    assert violations["exposed_control"] == 3
    assert violations["conversion_without_visit"] == 2
    assert violations["not_binary_treatment"] == 1
    assert violations["nan_f3"] == 1
    assert set(result["failures"]) == {
        "exposed_control",
        "conversion_without_visit",
        "not_binary_treatment",
        "nan_f3",
    }


def test_unequal_split_shares_fail(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    write_parquet(path, synthetic_columns(1000))
    con = duckdb.connect()
    skewed = tmp_path / "skewed.parquet"
    con.execute(
        f"""
        COPY (SELECT * REPLACE (CASE WHEN row_id < 100 THEN 'test' ELSE split END AS split)
              FROM read_parquet('{path.as_posix()}'))
        TO '{skewed.as_posix()}' (FORMAT parquet)
        """
    )
    assert "split_shares" in checks.structural_checks(con, skewed)["failures"]


def test_duplicate_feature_rows_counts_every_copy(tmp_path: Path) -> None:
    columns = synthetic_columns(100)
    for name in [c for c in columns if c.startswith("f")]:
        columns[name][1] = columns[name][0]
        columns[name][2] = columns[name][0]
    path = tmp_path / "rows.parquet"
    write_parquet(path, columns)
    assert checks.duplicate_feature_rows(duckdb.connect(), path) == 3


def test_standardized_mean_difference_recovers_a_planted_shift(tmp_path: Path) -> None:
    columns = synthetic_columns(200_000)
    columns["f5"] = columns["f5"] + 0.5 * columns["treatment"]
    path = tmp_path / "rows.parquet"
    write_parquet(path, columns)
    smd = checks.standardized_mean_differences(duckdb.connect(), path)
    assert abs(smd["f5"] - 0.5) < 0.02
    assert abs(smd["f0"]) < 0.02


def test_treatment_classifier_auc_is_near_half_when_randomised() -> None:
    train, test = synthetic_columns(20_000, seed=1), synthetic_columns(20_000, seed=2)
    result = checks.treatment_classifier_auc(*features(train), *features(test))
    assert result["ci95_low"] < 0.5 < result["ci95_high"]


def test_treatment_classifier_auc_detects_a_leaking_feature() -> None:
    train, test = synthetic_columns(20_000, seed=1), synthetic_columns(20_000, seed=2)
    for columns in (train, test):
        columns["f0"] = columns["f0"] + 3 * columns["treatment"]
    assert checks.treatment_classifier_auc(*features(train), *features(test))["auc"] > 0.9


def test_auc_standard_error_matches_the_closed_form_at_half() -> None:
    n = 10_000
    expected = np.sqrt((0.25 + 2 * (n - 1) / 12) / n**2)
    assert np.isclose(checks.auc_standard_error(0.5, n, n), expected)


def features(columns: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x = np.column_stack([v for k, v in columns.items() if k.startswith("f")])
    return x.astype(np.float32), columns["treatment"]
