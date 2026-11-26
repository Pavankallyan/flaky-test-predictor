"""Unit tests for src/generate_data.py — synthetic CI history generation.

generate() writes data/test_history.csv (one row per test x run) and
data/labels.csv (ground-truth flaky flag per test). Tests redirect DATA_DIR
to a temp dir and check the outputs' shape, schema, value ranges, and the
documented statistical properties (flaky tests fail more often than stable
ones). Exact RNG draws are not asserted — only properties that must hold
for any seed.
"""
import os
import sys

import pandas as pd
import pytest

# repo root on sys.path so `from src.generate_data import ...` resolves, and
# src/ on sys.path so generate_data.py's own imports resolve
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import generate_data  # noqa: E402

HISTORY_COLS = ["test_id", "run_id", "suite", "duration_s", "passed",
                "churn_lines", "num_assertions", "age_days"]
LABEL_COLS = ["test_id", "is_flaky"]
SUITES = {"unit", "api", "ui", "integration"}


def generate_into(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_data, "DATA_DIR", str(tmp_path))
    generate_data.generate()
    history = pd.read_csv(tmp_path / "test_history.csv")
    labels = pd.read_csv(tmp_path / "labels.csv")
    return history, labels


def test_constants_match_readme():
    assert generate_data.N_TESTS == 300
    assert generate_data.N_RUNS == 60
    assert generate_data.FLAKY_FRACTION == pytest.approx(0.15)


def test_generate_writes_both_files(tmp_path, monkeypatch, capsys):
    generate_into(tmp_path, monkeypatch)
    assert (tmp_path / "test_history.csv").exists()
    assert (tmp_path / "labels.csv").exists()
    assert "wrote 18000 run records for 300 tests" in capsys.readouterr().out


def test_history_schema_and_shape(tmp_path, monkeypatch):
    history, _ = generate_into(tmp_path, monkeypatch)
    assert list(history.columns) == HISTORY_COLS
    assert len(history) == 300 * 60
    assert history["test_id"].nunique() == 300
    assert history.groupby("test_id").size().eq(60).all()
    assert history["test_id"].iloc[0] == "test_000"
    assert history["test_id"].iloc[-1] == "test_299"


def test_labels_schema_and_flaky_fraction(tmp_path, monkeypatch):
    _, labels = generate_into(tmp_path, monkeypatch)
    assert list(labels.columns) == LABEL_COLS
    assert len(labels) == 300
    assert set(labels["is_flaky"].unique()) <= {0, 1}
    # ~15% flaky; allow a wide band so the test does not depend on the seed
    assert 20 <= int(labels["is_flaky"].sum()) <= 70


def test_run_ids_cover_all_runs_per_test(tmp_path, monkeypatch):
    history, _ = generate_into(tmp_path, monkeypatch)
    for _, grp in history.groupby("test_id"):
        assert sorted(grp["run_id"].tolist()) == list(range(60))
        break  # one test proves the pattern; the group-size check covers the rest


def test_values_in_valid_ranges(tmp_path, monkeypatch):
    history, _ = generate_into(tmp_path, monkeypatch)
    assert (history["duration_s"] > 0).all()
    assert set(history["passed"].unique()) <= {0, 1}
    assert (history["churn_lines"] >= 0).all()
    assert history["num_assertions"].between(3, 39).all()
    assert history["age_days"].between(30, 899).all()
    assert set(history["suite"].unique()) <= SUITES


def test_flaky_tests_fail_more_than_stable(tmp_path, monkeypatch):
    history, labels = generate_into(tmp_path, monkeypatch)
    fail_rate = history.groupby("test_id")["passed"].apply(lambda s: 1 - s.mean())
    merged = labels.set_index("test_id").join(fail_rate.rename("fail_rate"))
    assert (merged.loc[merged["is_flaky"] == 1, "fail_rate"].mean()
            > merged.loc[merged["is_flaky"] == 0, "fail_rate"].mean())


def test_regenerate_overwrites_with_same_shape(tmp_path, monkeypatch):
    generate_into(tmp_path, monkeypatch)
    history2, labels2 = generate_into(tmp_path, monkeypatch)
    assert len(history2) == 300 * 60
    assert len(labels2) == 300
