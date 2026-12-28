from math import isclose, sqrt
from pathlib import Path

import duckdb
import numpy as np
from conftest import write_parquet

from uplift_budget import rates
from uplift_budget.config import FEATURES


def test_uplift_se_matches_the_hand_calculation() -> None:
    expected = sqrt(0.1 * 0.9 / 900 + 0.05 * 0.95 / 100)
    assert isclose(rates.uplift_se(0.1, 0.05, 900, 100), expected)


def known_rows() -> dict[str, np.ndarray]:
    # 10 treated rows with 4 visits and 2 conversions; 10 control rows with 2 visits, 1 conversion.
    treatment = np.repeat([1, 0], 10)
    visit = np.array([1] * 4 + [0] * 6 + [1] * 2 + [0] * 8)
    conversion = np.array([1] * 2 + [0] * 8 + [1] + [0] * 9)
    exposure = np.array([1] * 5 + [0] * 15)
    columns = {f: np.zeros(20) for f in FEATURES}
    return {
        **columns,
        "treatment": treatment,
        "conversion": conversion,
        "visit": visit,
        "exposure": exposure,
    }


def test_arm_rates_counts_each_arm(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    write_parquet(path, known_rows())
    splits = ["train", "validation", "test"]
    result = rates.arm_rates(duckdb.connect(), path, splits)

    assert result["arms"]["treated"] == {"rows": 10, "conversion": 2, "visit": 4, "exposure": 5}
    assert result["treated_share"] == 0.5
    assert result["exposure_rate_treated"] == 0.5
    assert isclose(result["conversion"]["uplift"], 0.1)
    assert isclose(result["visit"]["rate_control"], 0.2)
    low, high = result["conversion"]["uplift_ci95"]
    assert low < 0.1 < high


def test_arm_rates_uses_only_the_requested_splits(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    write_parquet(path, known_rows())
    assert rates.arm_rates(duckdb.connect(), path, ["validation", "test"])["rows"] == 8


def test_precision_table_shrinks_with_the_square_root_of_group_size() -> None:
    summary = {
        "treated_share": 0.85,
        "conversion": {"rate_treated": 0.003, "rate_control": 0.002, "uplift": 0.001},
        "visit": {"rate_treated": 0.05, "rate_control": 0.04, "uplift": 0.01},
    }
    table = rates.precision_table(summary, {"validation": 1_000_000}, [0.01, 0.04])
    se = {(row["share"], row["outcome"]): row["se"] for row in table}
    assert len(table) == 4
    assert isclose(se[(0.01, "conversion")] / se[(0.04, "conversion")], 2.0)
