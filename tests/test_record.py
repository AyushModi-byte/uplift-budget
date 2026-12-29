import json
from pathlib import Path

import pytest

from uplift_budget import record


def test_write_results_replaces_one_section_and_keeps_the_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"kept": {"a": 1}, "replaced": {"b": 2}}))
    monkeypatch.setattr(record, "RESULTS_PATH", path)

    record.write_results("replaced", {"c": 3})
    record.write_results("added", {"d": 4})

    assert json.loads(path.read_text()) == {
        "kept": {"a": 1},
        "replaced": {"c": 3},
        "added": {"d": 4},
    }


def test_write_results_creates_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    monkeypatch.setattr(record, "RESULTS_PATH", path)
    record.write_results("first", {"a": 1})
    assert json.loads(path.read_text()) == {"first": {"a": 1}}
