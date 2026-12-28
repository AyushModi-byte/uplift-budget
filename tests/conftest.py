import gzip
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from uplift_budget.config import FEATURES, SPLITS


def synthetic_columns(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Rows shaped like the Criteo data: randomised treatment and rare nested outcomes."""
    rng = np.random.default_rng(seed)
    columns: dict[str, np.ndarray] = {f: rng.normal(size=n) for f in FEATURES}
    treatment = (rng.random(n) < 0.85).astype(np.int64)
    visit = (rng.random(n) < 0.3).astype(np.int64)
    columns["treatment"] = treatment
    columns["conversion"] = visit * (rng.random(n) < 0.2)
    columns["visit"] = visit
    columns["exposure"] = treatment * (rng.random(n) < 0.1)
    return columns


def write_csv_gz(path: Path, columns: dict[str, np.ndarray]) -> None:
    names = list(columns)
    with gzip.open(path, "wt") as f:
        f.write(",".join(names) + "\n")
        for row in zip(*columns.values(), strict=True):
            f.write(",".join(str(v) for v in row) + "\n")


def write_parquet(path: Path, columns: dict[str, np.ndarray]) -> None:
    """Write rows with a row id and a split cycling through train, validation and test."""
    n = len(columns["treatment"])
    split_cycle = np.array(["train", "train", "train", "validation", "test"])
    table = pa.table({"row_id": np.arange(n), **columns, "split": split_cycle[np.arange(n) % 5]})
    assert set(table.column("split").to_pylist()) == set(SPLITS)
    con = duckdb.connect()
    con.register("t", table)
    con.execute(f"COPY t TO '{path.as_posix()}' (FORMAT parquet)")
    con.close()
