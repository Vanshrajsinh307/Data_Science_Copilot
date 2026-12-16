"""Tests for dataset profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from datapilot.profiling import coerce_datetime_columns, profile_dataframe


def _toy_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [f"C-{i}" for i in range(12)],
            "age": [21, 35, np.nan, 42, 29, 51, 38, 27, 45, 33, 60, 24],
            "plan": ["basic", "pro", "basic", "basic", "pro", "basic", "pro", "basic", "pro", "basic", "basic", "pro"],
            "signup_date": pd.date_range("2024-01-01", periods=12, freq="D").astype(str),
            "notes": ["a long free text note " * 4] * 12,
            "churn": ["No", "Yes", "No", "No", "Yes", "No", "No", "No", "Yes", "No", "No", "No"],
        }
    )


def test_profile_detects_roles_and_missing_values() -> None:
    df = _toy_frame()
    coerced, converted = coerce_datetime_columns(df)
    profile = profile_dataframe(coerced, converted)

    assert profile.n_rows == 12
    assert profile.n_columns == 6
    assert "signup_date" in converted
    assert profile.column("customer_id").role == "id"
    assert profile.column("age").role == "numeric"
    assert profile.column("plan").role == "categorical"
    assert profile.column("signup_date").role == "datetime"
    assert profile.column("notes").role == "text"

    age = profile.column("age")
    assert age.missing_count == 1
    assert age.missing_pct == 8.3
    assert age.stats["min"] == 21
    assert age.stats["max"] == 60

    plan = profile.column("plan")
    assert plan.top_values[0]["value"] == "basic"
    assert plan.top_values[0]["count"] == 7


def test_profile_warns_about_small_and_duplicate_data() -> None:
    df = pd.DataFrame({"x": [1, 1, 2], "y": [5, 5, 6]})
    profile = profile_dataframe(df)
    joined = " ".join(profile.warnings)
    assert "Small dataset" in joined
    assert "duplicate" in joined.lower()
    assert profile.duplicate_rows == 1


def test_profile_handles_empty_column() -> None:
    df = pd.DataFrame({"all_null": [np.nan, np.nan], "value": [1, 2]})
    profile = profile_dataframe(df)
    joined = " ".join(profile.warnings)
    assert "completely empty" in joined
    assert profile.column("all_null").missing_pct == 100.0


def test_datetime_coercion_only_for_date_like_names() -> None:
    df = pd.DataFrame(
        {
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "code_date": ["abc", "def", "ghi"],
            "amount": [1, 2, 3],
        }
    )
    coerced, converted = coerce_datetime_columns(df)
    assert converted == ["order_date"]
    assert pd.api.types.is_datetime64_any_dtype(coerced["order_date"])
    assert not pd.api.types.is_datetime64_any_dtype(coerced["code_date"])
