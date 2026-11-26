"""Unit tests for src/train.py — training the flaky-test classifier.

train.py is a thin training script: make_model() builds the RandomForest,
main() runs stratified 5-fold CV on the labeled features, fits on an 80/20
split, prints honest metrics, and saves the model bundle. Tests train on
hand-built stable/flaky histories (same builders as test_score.py) so the
expected ranking is checkable by reading the test, plus one end-to-end run
of main() against the committed data with the model output redirected to a
temp dir.
"""
import os
import pickle
import sys

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

# repo root on sys.path so `from src.features import ...` resolves, and src/
# on sys.path so train.py's own `from features import ...` resolves
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import train  # noqa: E402
from src.features import FEATURE_COLS, build_features, load_labeled  # noqa: E402

COLS = ["test_id", "run_id", "passed", "duration_s", "churn_lines",
        "num_assertions", "age_days"]


def make_history(rows):
    """rows: list of (test_id, run_id, passed, duration_s, churn_lines,
    num_assertions, age_days)"""
    return pd.DataFrame(rows, columns=COLS)


def stable_runs(test_id, n=8, duration=10.0):
    """A rock-stable test: always passes, steady timing, low churn."""
    return [(test_id, i, 1, duration, 5, 10, 100) for i in range(n)]


def flaky_runs(test_id, n=8):
    """A textbook flaky test: oscillates pass/fail, timing all over the place."""
    return [(test_id, i, 1 if i % 2 == 0 else 0, 5.0 + 5.0 * (i % 4), 5, 10, 100)
            for i in range(n)]


def labeled_features(n_each=6):
    """Features + labels for n_each stable and n_each flaky hand-built tests."""
    rows = []
    for i in range(n_each):
        rows += stable_runs(f"stable_{i}", duration=10.0 + i)
        rows += flaky_runs(f"flaky_{i}")
    feats = build_features(make_history(rows))
    labels = [0 if tid.startswith("stable") else 1 for tid in feats["test_id"]]
    return feats, labels


def test_make_model_config_matches_readme():
    clf = train.make_model()
    assert isinstance(clf, RandomForestClassifier)
    assert clf.n_estimators == 300
    assert clf.random_state == 42
    assert clf.class_weight == "balanced"


def test_make_model_fits_and_predicts_binary_labels():
    feats, labels = labeled_features()
    clf = train.make_model()
    clf.fit(feats[FEATURE_COLS].to_numpy(), labels)
    pred = clf.predict(feats[FEATURE_COLS].to_numpy())
    assert set(pred.tolist()) <= {0, 1}
    assert len(pred) == len(labels)


def test_make_model_is_deterministic():
    feats, labels = labeled_features()
    X = feats[FEATURE_COLS].to_numpy()
    pred_a = train.make_model().fit(X, labels).predict(X)
    pred_b = train.make_model().fit(X, labels).predict(X)
    assert (pred_a == pred_b).all()


def test_flaky_tests_score_higher_than_stable():
    feats, labels = labeled_features()
    clf = train.make_model()
    clf.fit(feats[FEATURE_COLS].to_numpy(), labels)
    proba = clf.predict_proba(feats[FEATURE_COLS].to_numpy())[:, 1]
    flaky_p = [p for p, y in zip(proba, labels) if y == 1]
    stable_p = [p for p, y in zip(proba, labels) if y == 0]
    assert min(flaky_p) > max(stable_p)


def test_feature_importances_cover_all_features():
    feats, labels = labeled_features()
    clf = train.make_model()
    clf.fit(feats[FEATURE_COLS].to_numpy(), labels)
    assert len(clf.feature_importances_) == len(FEATURE_COLS)
    assert sum(clf.feature_importances_) == pytest.approx(1.0)


def test_main_trains_saves_and_reports(tmp_path, monkeypatch, capsys):
    # point the model output at a temp dir; the labeled data is read from
    # the committed data/ files, exactly as a real run does
    monkeypatch.setattr(train, "MODEL_DIR", str(tmp_path))
    train.main()
    out = capsys.readouterr().out
    assert "5-fold CV" in out
    assert "precision (flaky):" in out
    assert "recall    (flaky):" in out
    assert "F1        (flaky):" in out
    assert "confusion matrix" in out
    assert "feature importances:" in out
    assert "model saved" in out
    model_path = tmp_path / "flaky_model.pkl"
    assert model_path.exists()
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    assert bundle["features"] == FEATURE_COLS
    assert isinstance(bundle["model"], RandomForestClassifier)


def test_labeled_data_matches_readme_shape():
    df = load_labeled()
    assert len(df) == 300
    assert set(df.columns) == {"test_id"} | set(FEATURE_COLS) | {"is_flaky"}
    # 13% flaky per the README (39 of 300)
    assert int(df["is_flaky"].sum()) == 39
