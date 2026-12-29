import hashlib
from pathlib import Path

import duckdb
import numpy as np
import pytest
from conftest import synthetic_columns, write_csv_gz, write_parquet

from uplift_budget import data
from uplift_budget.config import FEATURES, SAMPLE_FRACTION, SPLIT_FRACTIONS, SPLITS


def test_stratified_assign_divides_every_stratum_in_the_fractions() -> None:
    strata = np.repeat([0, 1, 2], [1000, 200, 50])
    groups = data.stratified_assign(strata, (0.6, 0.2, 0.2), np.random.default_rng(1))
    for stratum, size in [(0, 1000), (1, 200), (2, 50)]:
        counts = np.bincount(groups[strata == stratum], minlength=3)
        assert counts.sum() == size
        assert np.all(np.abs(counts - np.array([0.6, 0.2, 0.2]) * size) <= 1)


def test_stratified_assign_is_reproducible_and_depends_on_the_seed() -> None:
    strata = np.random.default_rng(0).integers(0, 4, size=500)
    first = data.stratified_assign(strata, (0.5, 0.5), np.random.default_rng(7))
    again = data.stratified_assign(strata, (0.5, 0.5), np.random.default_rng(7))
    other = data.stratified_assign(strata, (0.5, 0.5), np.random.default_rng(8))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_stratified_assign_rejects_fractions_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        data.stratified_assign(np.zeros(10), (0.5, 0.4), np.random.default_rng(0))


def test_download_keeps_a_file_with_the_expected_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"criteo")
    dest = tmp_path / "out" / "copy.bin"
    data.download(source.as_uri(), dest, hashlib.sha256(b"criteo").hexdigest())
    assert dest.read_bytes() == b"criteo"


def test_download_rejects_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    dest = tmp_path / "copy.bin"
    with pytest.raises(ValueError, match="SHA-256"):
        data.download(source.as_uri(), dest, hashlib.sha256(b"criteo").hexdigest())
    assert list(tmp_path.iterdir()) == [source]


def test_build_dataset_keeps_csv_order_and_writes_a_stratified_split_and_sample(
    tmp_path: Path,
) -> None:
    n = 5000
    columns = synthetic_columns(n)
    columns["f0"] = np.arange(n, dtype=np.float64)
    write_csv_gz(tmp_path / "rows.csv.gz", columns)
    full, sample = tmp_path / "full.parquet", tmp_path / "sample.parquet"

    data.build_dataset(tmp_path / "rows.csv.gz", full, sample)

    con = duckdb.connect()
    rows = con.execute(f"SELECT * FROM read_parquet('{full.as_posix()}')").fetchnumpy()
    assert np.array_equal(rows["row_id"], np.arange(n))
    assert np.array_equal(rows["f0"], np.arange(n, dtype=np.float32))
    assert rows["f1"].dtype == np.float32
    assert not (tmp_path / "full.interim.parquet").exists()
    for name, fraction in zip(SPLITS, SPLIT_FRACTIONS, strict=True):
        in_split = rows["split"] == name
        assert abs(in_split.mean() - fraction) < 0.002
        treated = rows["treatment"] == 1
        assert (
            abs(
                rows["conversion"][in_split & treated].sum()
                - fraction * rows["conversion"][treated].sum()
            )
            <= 1
        )

    picked = con.execute(
        f"""
        SELECT s.row_id, s.split = f.split AS same_split, s.f0 = f.f0 AS same_row
        FROM read_parquet('{sample.as_posix()}') s
        JOIN read_parquet('{full.as_posix()}') f USING (row_id)
        """
    ).fetchnumpy()
    assert abs(len(picked["row_id"]) - SAMPLE_FRACTION * n) <= 12
    assert picked["same_split"].all() and picked["same_row"].all()
    assert set(FEATURES) <= set(rows)


def test_seen_in_train_flags_validation_rows_whose_features_appear_in_train(
    tmp_path: Path,
) -> None:
    columns = synthetic_columns(10)
    # Rows 0-2 and 5-7 are train, rows 3 and 8 are validation (see write_parquet).
    for f in FEATURES:
        columns[f][8] = columns[f][1]
    path = tmp_path / "rows.parquet"
    write_parquet(path, columns)
    assert data.seen_in_train(duckdb.connect(), path).tolist() == [False, True]
