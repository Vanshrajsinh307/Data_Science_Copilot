"""Smoke tests for the Streamlit interface using Streamlit's AppTest harness."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _button(at: AppTest, label: str):
    return next(button for button in at.button if button.label == label)


def _metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def test_landing_page_renders_without_errors() -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert _button(at, "Analyze dataset")
    assert at.metric == []


def test_sample_analysis_flow_renders_results() -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    _button(at, "Analyze dataset").click().run()

    assert not at.exception
    metrics = _metrics(at)
    assert metrics["Rows"] == "650"
    assert metrics["Columns"] == "10"
    assert metrics["Best model"] in {"Logistic Regression", "Random Forest", "Gradient Boosting"}
    assert len(at.tabs) == 4
    assert len(at.get("download_button")) == 2


def test_explore_only_flow() -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox[1].set_value("Explore only (no modelling)").run()
    _button(at, "Analyze dataset").click().run()

    assert not at.exception
    metrics = _metrics(at)
    assert metrics["Task"] == "Explore only"
    assert "Best model" not in metrics


def test_invalid_target_shows_friendly_error() -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox[1].set_value("customer_id").run()
    _button(at, "Analyze dataset").click().run()

    assert not at.exception
    assert at.error, "an explanation error should be shown for an identifier target"
    assert "prediction target" in at.error[0].value
    assert at.session_state["current_result"] is None


def test_switching_sample_to_regression_dataset() -> None:
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.selectbox[0].set_value("House prices — regression (520 rows)").run()
    _button(at, "Analyze dataset").click().run()

    assert not at.exception
    metrics = _metrics(at)
    assert metrics["Rows"] == "520"
    assert any(label.startswith("Best CV R") for label in metrics)


def test_csv_loader_reads_bytes() -> None:
    import app as app_module

    raw = (SAMPLE_DIR / "iris.csv").read_bytes()
    frame = app_module._load_csv_bytes(raw)
    assert frame.shape == (150, 5)
    assert list(frame.columns) == ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
