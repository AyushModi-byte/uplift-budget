import json
import os
import platform
import subprocess
from datetime import date
from typing import Any

import duckdb
import lightgbm as lgb

from uplift_budget.config import DATA_SHA256, FULL_PARQUET, RESULTS_PATH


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
        "lightgbm": lgb.__version__,
    }


def run_info() -> dict[str, Any]:
    """Date, commit and hardware, recorded with every section of results.json."""
    return {"date": date.today().isoformat(), **git_commit(), "hardware": hardware()}


def dataset_info() -> dict[str, str]:
    """The Parquet file a run read, and the hash of the download it was built from."""
    return {"path": FULL_PARQUET.as_posix(), "source_sha256": DATA_SHA256}


def write_results(section: str, values: dict[str, Any]) -> None:
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    results[section] = values
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
