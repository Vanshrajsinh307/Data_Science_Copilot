"""Tests for automatic task detection."""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.profiling import profile_dataframe
from datapilot.task import AUTO_TARGET, NO_TARGET, detect_task


def _frame(target_counts: dict[str, int], name: str = "churn") -> pd.DataFrame:
    rows = target_counts.get("Yes", 0) + target_counts.get("No", 0) + target_counts.get("Maybe", 0)
    target = ["Yes"] * target_counts.get("Yes", 0) + ["No"] * target_counts.get("No", 0) + ["Maybe"] * target_counts.get("Maybe", 0)
    return pd.DataFrame(
        {
            "record_id": [f"R{i}" for i in range(rows)],
            "tenure": list(range(rows)),
            "plan": ["basic", "pro"] * (rows // 2) + ["basic"] * (rows % 2),
            name: target,
        }
    )


def test_auto_detects_binary_categorical_target() -> None:
    df = _frame({"Yes": 10, "No": 30})
    task = detect_task(df, profile_dataframe(df), AUTO_TARGET)
    assert task.target == "churn"
    assert task.task_type == "classification"
    assert task.n_classes == 2
    assert task.candidates[0]["name"] == "churn"


def test_auto_detects_regression_target() -> None:
    df = _frame({"Yes": 20, "No": 20})
    df = df.drop(columns=["churn"]).rename(columns={"record_id": "property_id"})
    df["area"] = [100 + i * 3 for i in range(len(df))]
    df["price"] = [1000 + i * 55 for i in range(len(df))]
    task = detect_task(df, profile_dataframe(df), AUTO_TARGET)
    assert task.target == "price"
    assert task.task_type == "regression"
    assert task.n_classes is None


def test_binary_numeric_target_is_classified_as_classification() -> None:
    df = _frame({"Yes": 15, "No": 25})
    df["churned_flag"] = (df["churn"] == "Yes").astype(int)
    df = df.rename(columns={"churned_flag": "target"}).drop(columns=["churn"])
    task = detect_task(df, profile_dataframe(df), "target")
    assert task.task_type == "classification"


def test_multiclass_target() -> None:
    df = _frame({"Yes": 10, "No": 10, "Maybe": 10}, name="outcome")
    task = detect_task(df, profile_dataframe(df), AUTO_TARGET)
    assert task.target == "outcome"
    assert task.task_type == "classification"
    assert task.n_classes == 3


def test_no_target_returns_exploratory_task() -> None:
    df = _frame({"Yes": 10, "No": 30})
    task = detect_task(df, profile_dataframe(df), NO_TARGET)
    assert task.task_type == "none"
    assert task.target is None
    assert task.candidates


def test_identifier_target_is_rejected() -> None:
    df = _frame({"Yes": 10, "No": 30})
    with pytest.raises(ValueError, match="identifier|cannot be used"):
        detect_task(df, profile_dataframe(df), "record_id")


def test_missing_target_column_is_rejected() -> None:
    df = _frame({"Yes": 10, "No": 30})
    with pytest.raises(ValueError, match="not found"):
        detect_task(df, profile_dataframe(df), "does_not_exist")


def test_constant_target_is_rejected() -> None:
    df = pd.DataFrame({"x": range(20), "target": ["same"] * 20})
    with pytest.raises(ValueError, match="fewer than two"):
        detect_task(df, profile_dataframe(df), "target")
