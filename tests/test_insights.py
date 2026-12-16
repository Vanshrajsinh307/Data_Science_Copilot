"""Tests for the deterministic report and the optional LLM hook."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from datapilot import LLMConfig, analyze_dataframe, generate_report
from datapilot.insights import _parse_json_object, build_template_report

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _analyzed(filename: str):
    return analyze_dataframe(pd.read_csv(SAMPLE_DIR / filename))


def test_template_report_is_grounded_in_results() -> None:
    result = _analyzed("customer_churn.csv")
    report = result.report
    modeling = result.modeling
    assert modeling is not None
    best = modeling.best()
    assert best is not None

    assert best.name in report.headline
    assert f"{best.cv_mean:.3f}" in report.headline
    joined = " ".join(report.findings)
    assert "churn" in joined
    assert "baseline" in joined.lower()
    assert "duplicate" in joined.lower()
    assert report.recommendations
    assert report.source == "template"
    assert report.model is None


def test_template_report_markdown_has_sections() -> None:
    result = _analyzed("house_prices.csv")
    markdown = result.report.to_markdown()
    assert markdown.startswith("# ")
    assert "## Findings" in markdown
    assert "## Recommendations" in markdown
    assert "deterministic template" in markdown


def test_exploratory_report_lists_target_candidates() -> None:
    df = pd.read_csv(SAMPLE_DIR / "iris.csv").head(50)
    result = analyze_dataframe(df, target="__none__")
    assert result.modeling is None
    report = build_template_report(result.profile, result.task, None)
    assert any("target" in rec.lower() for rec in report.recommendations)


def test_llm_failure_falls_back_to_template(monkeypatch) -> None:
    df = pd.read_csv(SAMPLE_DIR / "iris.csv").head(60)
    profile_bundle = analyze_dataframe(df, target="species")
    config = LLMConfig(base_url="http://127.0.0.1:9/v1", api_key="not-a-real-key", model="fake-model", timeout=1.0)

    def _boom(_config, _facts):
        raise ConnectionError("endpoint unreachable")

    monkeypatch.setattr("datapilot.insights._call_llm", _boom)
    report = generate_report(
        profile_bundle.profile, profile_bundle.task, profile_bundle.modeling, None, llm=config
    )
    assert report.source == "template"
    assert any("LLM report unavailable" in w for w in report.warnings)
    # The secret key must never leak into the report or warnings.
    assert all("not-a-real-key" not in w for w in report.warnings)


def test_llm_success_is_used_when_available(monkeypatch) -> None:
    df = pd.read_csv(SAMPLE_DIR / "iris.csv").head(60)
    bundle = analyze_dataframe(df, target="species")
    config = LLMConfig(base_url="https://example.invalid/v1", api_key="placeholder", model="demo-model")

    from datapilot.insights import Report

    def _fake_call(_config, _facts):
        return Report(
            headline="LLM headline",
            summary="LLM summary derived from facts.",
            findings=["Finding one", "Finding two", "Finding three"],
            recommendations=["Do this"],
            source="llm",
            model=_config.model,
        )

    monkeypatch.setattr("datapilot.insights._call_llm", _fake_call)
    report = generate_report(bundle.profile, bundle.task, bundle.modeling, None, llm=config)
    assert report.source == "llm"
    assert report.model == "demo-model"
    assert report.headline == "LLM headline"
    assert report.warnings  # quality warnings are carried over to the LLM report
    assert "demo-model" in report.to_markdown()


def test_parse_json_object_handles_fences_and_prose() -> None:
    fenced = '```json\n{"headline": "H", "summary": "S", "findings": ["a"]}\n```'
    assert _parse_json_object(fenced)["headline"] == "H"
    prose = 'Here you go:\n{"headline": "H2", "summary": "S2", "findings": ["b"]}\nHope this helps.'
    assert _parse_json_object(prose)["findings"] == ["b"]
