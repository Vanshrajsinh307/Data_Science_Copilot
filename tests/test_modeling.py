"""Tests for the modelling engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datapilot.modeling import train_and_compare
from datapilot.profiling import profile_dataframe


def _classification_frame(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    category = rng.choice(["alpha", "beta"], size=n)
    logit = 2.2 * x1 - 1.5 * x2 + np.where(category == "alpha", 1.4, 0.0)
    labels = np.where(logit > 0, "yes", "no")
    flip = rng.random(n) < 0.05
    labels = np.where(flip, np.where(labels == "yes", "no", "yes"), labels)
    return pd.DataFrame({"x1": x1, "x2": x2, "category": category, "target": labels})


def _regression_frame(n: int = 240, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 10, size=n)
    x2 = rng.normal(size=n)
    category = rng.choice(["north", "south", "east"], size=n)
    y = 12.0 * x1 - 4.0 * x2 + np.where(category == "north", 15.0, 0.0) + rng.normal(0, 2.0, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "category": category, "target": y})


def test_classification_trains_all_models_and_picks_a_learner() -> None:
    df = _classification_frame()
    profile = profile_dataframe(df)
    result = train_and_compare(df, "classification", "target", profile)

    names = [m.name for m in result.models]
    assert names == ["Logistic Regression", "Random Forest", "Gradient Boosting", "Baseline (majority class)"] or set(names) == {
        "Baseline (majority class)",
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
    }
    assert result.task_type == "classification"
    assert result.metric == "roc_auc"
    assert result.metric_label == "ROC-AUC"
    assert result.classes == ["no", "yes"]

    best = result.best()
    baseline = result.baseline()
    assert best is not None and baseline is not None
    assert best.name != baseline.name
    assert best.cv_mean is not None and best.cv_mean > 0.85
    assert baseline.cv_mean == pytest.approx(0.5, abs=0.05)
    assert best.test_metrics["roc_auc"] > 0.8
    assert "accuracy" in best.test_metrics

    # Explainability outputs for the winner.
    assert best.importances and set(best.importances[0]) == {"feature", "importance"}
    assert best.importances[0]["feature"] in {"x1", "x2", "category"}
    assert best.confusion is not None
    assert best.confusion["labels"] == ["no", "yes"]
    assert sum(map(sum, best.confusion["matrix"])) == result.n_test
    assert best.train_score is not None


def test_regression_beats_baseline_and_explains_best_model() -> None:
    df = _regression_frame()
    profile = profile_dataframe(df)
    result = train_and_compare(df, "regression", "target", profile)

    assert result.task_type == "regression"
    assert result.metric == "r2"
    assert result.classes is None

    best = result.best()
    baseline = result.baseline()
    assert best is not None and baseline is not None
    assert best.name != baseline.name
    assert best.cv_mean is not None and best.cv_mean > 0.8
    assert baseline.cv_mean is not None and baseline.cv_mean < 0.2
    assert best.test_metrics["r2"] > 0.75
    assert {"r2", "mae", "rmse"} <= set(best.test_metrics)
    assert best.confusion is None
    assert best.importances, "every winning model should have importances (native or permutation)"
    assert best.importances[0]["feature"] == "x1"


def test_multiclass_uses_macro_f1() -> None:
    rng = np.random.default_rng(5)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    labels = np.where(x1 > 0.8, "c", np.where(x2 > 0.3, "b", "a"))
    df = pd.DataFrame({"x1": x1, "x2": x2, "label": labels})
    result = train_and_compare(df, "classification", "label", profile_dataframe(df))

    assert result.metric == "f1_macro"
    assert result.classes == ["a", "b", "c"]
    best = result.best()
    assert best is not None
    assert "f1_macro" in best.test_metrics
    assert best.confusion["labels"] == ["a", "b", "c"]


def test_missing_target_rows_are_dropped() -> None:
    df = _classification_frame(n=120)
    df.loc[:9, "target"] = np.nan
    result = train_and_compare(df, "classification", "target", profile_dataframe(df))
    assert result.n_train + result.n_test == 110


def test_missing_feature_values_and_categories_are_handled() -> None:
    df = _classification_frame(n=180)
    df.loc[::7, "x1"] = np.nan
    df.loc[::11, "category"] = None
    result = train_and_compare(df, "classification", "target", profile_dataframe(df))
    assert result.best() is not None
    assert result.best().error is None


def test_no_usable_features_raises() -> None:
    df = pd.DataFrame({"row_id": [f"id-{i}" for i in range(40)], "target": ["yes", "no"] * 20})
    with pytest.raises(ValueError, match="No usable feature columns"):
        train_and_compare(df, "classification", "target", profile_dataframe(df))


def test_single_class_target_raises() -> None:
    df = pd.DataFrame({"x": range(30), "target": ["same"] * 30})
    with pytest.raises(ValueError):
        train_and_compare(df, "classification", "target", profile_dataframe(df))


def test_non_numeric_regression_target_raises() -> None:
    df = pd.DataFrame({"x": range(30), "target": ["text"] * 30})
    with pytest.raises(ValueError):
        train_and_compare(df, "regression", "target", profile_dataframe(df))
