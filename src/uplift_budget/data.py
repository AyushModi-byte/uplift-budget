import hashlib
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from uplift_budget.config import (
    BINARY_COLUMNS,
    DUCKDB_MEMORY_LIMIT,
    FEATURES,
    OUTCOMES,
    SAMPLE_FRACTION,
    SEED,
    SPLIT_FRACTIONS,
    SPLITS,
)

CHUNK_BYTES = 1 << 20


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, sha256: str) -> None:
    """Download url to dest unless a file with the expected hash is already there."""
    if dest.exists() and file_sha256(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        while chunk := response.read(CHUNK_BYTES):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise ValueError(f"SHA-256 of {url} is {digest.hexdigest()}, expected {sha256}")
    partial.replace(dest)


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{DUCKDB_MEMORY_LIMIT}'")
    # Row order must match the CSV so that row ids, and therefore the split, are reproducible.
    con.execute("SET preserve_insertion_order = true")
    return con


def stratified_assign(
    strata: np.ndarray, fractions: Sequence[float], rng: np.random.Generator
) -> np.ndarray:
    """Give each row a group index so that every stratum is divided in the given fractions."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {sum(fractions)}")
    groups = np.empty(len(strata), dtype=np.int8)
    for stratum in np.unique(strata):
        rows = rng.permutation(np.flatnonzero(strata == stratum))
        edges = np.floor(np.cumsum(fractions)[:-1] * len(rows)).astype(np.int64)
        for group, part in enumerate(np.split(rows, edges)):
            groups[part] = group
    return groups


def csv_to_parquet(con: duckdb.DuckDBPyConnection, csv_path: Path, parquet_path: Path) -> None:
    """Stream the compressed CSV into Parquet with float32 features, keeping row order."""
    features = ", ".join(f"CAST({f} AS FLOAT) AS {f}" for f in FEATURES)
    # Binary columns are kept as read; the structural checks verify they hold only 0 and 1.
    con.execute(
        f"""
        COPY (
            SELECT {features}, {", ".join(BINARY_COLUMNS)}
            FROM read_csv(?, header = true)
        ) TO '{parquet_path.as_posix()}' (FORMAT parquet)
        """,
        [csv_path.as_posix()],
    )


def add_split(con: duckdb.DuckDBPyConnection, source: Path, dest: Path) -> None:
    """Write source with a row id and a seeded split stratified by treatment and conversion."""
    # The row id is the position in the file, which follows the CSV order.
    source_rows = f"""
        SELECT file_row_number AS row_id, * EXCLUDE (file_row_number)
        FROM read_parquet('{source.as_posix()}', file_row_number = true)
    """
    rows = con.execute(
        f"SELECT row_id, treatment, conversion FROM ({source_rows}) ORDER BY row_id"
    ).fetchnumpy()
    strata = rows["treatment"].astype(np.int64) * 2 + rows["conversion"].astype(np.int64)
    codes = stratified_assign(strata, SPLIT_FRACTIONS, np.random.default_rng(SEED))
    splits = pa.table({"row_id": rows["row_id"], "split_code": codes})
    names = " ".join(f"WHEN {code} THEN '{name}'" for code, name in enumerate(SPLITS))
    con.register("splits", splits)
    con.execute(
        f"""
        COPY (
            SELECT r.*, CASE s.split_code {names} END AS split
            FROM ({source_rows}) r JOIN splits s USING (row_id)
            ORDER BY row_id
        ) TO '{dest.as_posix()}' (FORMAT parquet)
        """
    )
    con.unregister("splits")


def write_sample(con: duckdb.DuckDBPyConnection, full: Path, dest: Path) -> None:
    """Write a seeded sample, stratified by split, treatment and conversion."""
    rows = con.execute(
        """
        SELECT row_id, list_position(?, split) AS split_code, treatment, conversion
        FROM read_parquet(?) ORDER BY row_id
        """,
        [list(SPLITS), full.as_posix()],
    ).fetchnumpy()
    strata = (
        rows["split_code"].astype(np.int64) * 4
        + rows["treatment"].astype(np.int64) * 2
        + rows["conversion"].astype(np.int64)
    )
    # A different seed from the split, so the sample is not tied to the split's permutation.
    groups = stratified_assign(
        strata, (SAMPLE_FRACTION, 1 - SAMPLE_FRACTION), np.random.default_rng(SEED + 1)
    )
    con.register("chosen", pa.table({"row_id": rows["row_id"][groups == 0]}))
    con.execute(
        f"""
        COPY (
            SELECT r.* FROM read_parquet(?) r SEMI JOIN chosen c USING (row_id)
            ORDER BY row_id
        ) TO '{dest.as_posix()}' (FORMAT parquet)
        """,
        [full.as_posix()],
    )
    con.unregister("chosen")


def build_dataset(csv_path: Path, full: Path, sample: Path) -> None:
    """Convert the CSV to Parquet with a split column, then write the sample."""
    full.parent.mkdir(parents=True, exist_ok=True)
    interim = full.with_name(full.stem + ".interim.parquet")
    con = connect()
    try:
        csv_to_parquet(con, csv_path, interim)
        add_split(con, interim, full)
        write_sample(con, full, sample)
    finally:
        con.close()
        interim.unlink(missing_ok=True)


def load_rows(con: duckdb.DuckDBPyConnection, path: Path, split: str) -> dict[str, np.ndarray]:
    """Feature matrix, treatment and outcomes of one split, in row order."""
    rows = con.execute(
        f"""
        SELECT {", ".join(FEATURES)}, treatment, {", ".join(OUTCOMES)}
        FROM read_parquet(?) WHERE split = ? ORDER BY row_id
        """,
        [path.as_posix(), split],
    ).fetchnumpy()
    return {
        "features": np.column_stack([rows[f] for f in FEATURES]).astype(np.float32),
        **{c: rows[c].astype(np.int64) for c in ["treatment", *OUTCOMES]},
    }


def seen_in_train(con: duckdb.DuckDBPyConnection, path: Path) -> np.ndarray:
    """For each validation row, in row order, whether a train row has the same features."""
    features = ", ".join(FEATURES)
    rows = con.execute(
        f"""
        SELECT v.row_id, s.{FEATURES[0]} IS NOT NULL AS seen
        FROM (SELECT row_id, {features} FROM read_parquet(?) WHERE split = 'validation') v
        LEFT JOIN (
            SELECT DISTINCT {features} FROM read_parquet(?) WHERE split = 'train'
        ) s USING ({features})
        ORDER BY v.row_id
        """,
        [path.as_posix(), path.as_posix()],
    ).fetchnumpy()
    return rows["seen"].astype(bool)
