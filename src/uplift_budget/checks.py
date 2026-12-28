from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from uplift_budget.config import BINARY_COLUMNS, FEATURES, SEED, SPLIT_FRACTIONS, SPLITS

ALL_COLUMNS = ["row_id", *FEATURES, *BINARY_COLUMNS, "split"]
SPLIT_SHARE_TOLERANCE = 1e-4

TREATMENT_CLASSIFIER_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "deterministic": True,
    "verbose": -1,
}
TREATMENT_CLASSIFIER_ROUNDS = 200


def source(path: Path) -> str:
    return f"read_parquet('{path.as_posix()}')"


def structural_checks(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, Any]:
    """Count rows that break the dataset's invariants; any nonzero count is a failure."""
    counts = {
        **{f"null_{c}": f"count(*) FILTER (WHERE {c} IS NULL)" for c in ALL_COLUMNS},
        **{f"nan_{f}": f"count(*) FILTER (WHERE isnan({f}))" for f in FEATURES},
        **{f"not_binary_{c}": f"count(*) FILTER (WHERE {c} NOT IN (0, 1))" for c in BINARY_COLUMNS},
        "duplicate_row_ids": "count(*) - count(DISTINCT row_id)",
        # Control rows were never eligible for the ad, so none can be exposed.
        "exposed_control": "count(*) FILTER (WHERE treatment = 0 AND exposure = 1)",
        # A conversion is counted after a visit to the advertiser's site.
        "conversion_without_visit": "count(*) FILTER (WHERE conversion = 1 AND visit = 0)",
    }
    exprs = ", ".join(f"{sql} AS {name}" for name, sql in counts.items())
    row = con.execute(f"SELECT count(*) AS rows, {exprs} FROM {source(path)}").fetchone()
    assert row is not None
    rows, *values = row
    violations = dict(zip(counts, values, strict=True))

    split_rows = dict(
        con.execute(f"SELECT split, count(*) FROM {source(path)} GROUP BY split").fetchall()
    )
    split_shares = {s: split_rows.get(s, 0) / rows for s in SPLITS}

    failures = [name for name, value in violations.items() if value]
    if set(split_rows) != set(SPLITS) or any(
        abs(split_shares[s] - f) > SPLIT_SHARE_TOLERANCE
        for s, f in zip(SPLITS, SPLIT_FRACTIONS, strict=True)
    ):
        failures.append("split_shares")
    return {
        "rows": rows,
        "split_rows": {s: split_rows.get(s, 0) for s in SPLITS},
        "split_shares": split_shares,
        "violations": violations,
        "duplicate_feature_rows": duplicate_feature_rows(con, path),
        "failures": failures,
    }


def duplicate_feature_rows(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    """Rows whose feature vector also appears on another row: reported, not a failure."""
    features = ", ".join(FEATURES)
    row = con.execute(
        f"""
        SELECT coalesce(sum(n), 0) FROM (
            SELECT count(*) AS n FROM {source(path)} GROUP BY {features} HAVING n > 1
        )
        """
    ).fetchone()
    assert row is not None
    return int(row[0])


def treatment_share_by_split(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, float]:
    rows = con.execute(
        f"SELECT split, avg(treatment) FROM {source(path)} GROUP BY split"
    ).fetchall()
    return {split: float(share) for split, share in sorted(rows)}


def standardized_mean_differences(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, float]:
    """(mean treated - mean control) / pooled standard deviation, for each feature."""
    exprs = ", ".join(
        f"""(avg({f}) FILTER (WHERE treatment = 1) - avg({f}) FILTER (WHERE treatment = 0))
            / sqrt((var_samp({f}) FILTER (WHERE treatment = 1)
                    + var_samp({f}) FILTER (WHERE treatment = 0)) / 2)"""
        for f in FEATURES
    )
    row = con.execute(f"SELECT {exprs} FROM {source(path)}").fetchone()
    assert row is not None
    return {f: float(value) for f, value in zip(FEATURES, row, strict=True)}


def load_features(
    con: duckdb.DuckDBPyConnection, path: Path, splits: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Features and treatment for the given splits, in row order."""
    data = con.execute(
        f"""
        SELECT {", ".join(FEATURES)}, treatment FROM {source(path)}
        WHERE list_contains(?, split) ORDER BY row_id
        """,
        [list(splits)],
    ).fetchnumpy()
    features = np.column_stack([data[f] for f in FEATURES]).astype(np.float32)
    return features, data["treatment"].astype(np.int8)


def auc_standard_error(auc: float, n_positive: int, n_negative: int) -> float:
    """Hanley and McNeil (1982) approximation."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    variance = (
        auc * (1 - auc) + (n_positive - 1) * (q1 - auc**2) + (n_negative - 1) * (q2 - auc**2)
    ) / (n_positive * n_negative)
    return float(np.sqrt(variance))


def treatment_classifier_auc(
    train_features: np.ndarray,
    train_treatment: np.ndarray,
    test_features: np.ndarray,
    test_treatment: np.ndarray,
) -> dict[str, float]:
    """Held-out AUC of a model that predicts treatment; 0.5 means the arms look alike."""
    model = lgb.train(
        {**TREATMENT_CLASSIFIER_PARAMS, "seed": SEED},
        lgb.Dataset(train_features, label=train_treatment),
        num_boost_round=TREATMENT_CLASSIFIER_ROUNDS,
    )
    auc = float(roc_auc_score(test_treatment, model.predict(test_features)))
    n_positive = int(test_treatment.sum())
    se = auc_standard_error(auc, n_positive, len(test_treatment) - n_positive)
    return {"auc": auc, "ci95_low": auc - 1.96 * se, "ci95_high": auc + 1.96 * se}
