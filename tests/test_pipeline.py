"""End-to-end tests for the analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datapilot import AUTO_TARGET, NO_TARGET, analyze_dataframe

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


@pytest.mark.parametrize(
    ("filename", "expected_target", "expected_task"),
    [
        ("customer_churn.csv", "churn", "classification"),
        ("house_prices.csv", "price", "regression"),
        ("iris.csv", "species", "classification"),
    ],
)
def test_sample_datasets_analyze_end_to_end(filename: str, expected_target: str, expected_task: str) -> None:
    df = pd.read_csv(SAMPLE_DIR / filename)
    result = analyze_dataframe(df)

    assert result.task.target == expected_target
    assert result.task.task_type == expected_task
    assert result.modeling is not None
    assert result.modeling.best() is not None
    assert result.modeling.best().name != result.modeling.baseline().name
    assert result.report.headline
    assert result.report.summary
    assert result.report.findings
    assert result.report.source == "template"

    # The whole result must be plain JSON data (no numpy scalars hiding inside).
    payload = json.dumps(result.to_dict())
    assert json.loads(payload)["task"]["target"] == expected_target


def test_explore_only_skips_modelling() -> None:
    df = pd.read_csv(SAMPLE_DIR / "customer_churn.csv").head(80)
    result = analyze_dataframe(df, target=NO_TARGET)

    assert result.task.task_type == "none"
    assert result.modeling is None
    assert result.task.candidates
    assert result.report.recommendations
    assert "Exploration" in result.report.headline


def test_manual_target_override() -> None:
    df = pd.read_csv(SAMPLE_DIR / "house_prices.csv")
    result = analyze_dataframe(df, target="age_years")

    assert result.task.task_type == "regression"
    assert result.task.target == "age_years"
    assert result.modeling is not None
    assert "age_years" in result.report.summary


def test_run_models_false_gives_profile_only() -> None:
    df = pd.read_csv(SAMPLE_DIR / "iris.csv").head(40)
    result = analyze_dataframe(df, run_models=False)
    assert result.modeling is None
    assert result.profile.n_rows == 40


def test_invalid_target_raises_friendly_error() -> None:
    df = pd.read_csv(SAMPLE_DIR / "customer_churn.csv")
    with pytest.raises(ValueError, match="cannot be used as a prediction target"):
        analyze_dataframe(df, target="customer_id")
    with pytest.raises(ValueError, match="not found"):
        analyze_dataframe(df, target="missing_column")


def test_empty_dataframe_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        analyze_dataframe(pd.DataFrame())


def test_column_names_are_cleaned_and_deduplicated() -> None:
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame(
        {
            " signal ": rng.normal(size=n),
            "signal": rng.normal(size=n),
            "outcome": rng.choice(["a", "b"], size=n),
        }
    )
    result = analyze_dataframe(df, target="outcome")
    names = [c.name for c in result.profile.columns]
    assert names == ["signal", "signal_2", "outcome"]
    assert result.modeling is not None


def test_modelling_problem_is_reported_without_crashing() -> None:
    # Every feature is an identifier, so modelling cannot run but profiling should still work.
    df = pd.DataFrame({"row_id": [f"R{i}" for i in range(30)], "label": ["yes", "no"] * 15})
    result = analyze_dataframe(df, target="label")
    assert result.modeling is None
    assert result.modeling_error is not None
    assert result.report.headline
    assert any("Modelling skipped" in w for w in result.report.warnings)
