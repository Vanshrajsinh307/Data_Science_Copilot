"""Tests for the "Ask DataPilot" question-answering engine."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from datapilot import LLMConfig, analyze_dataframe, ask, example_questions

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _ask(answer_bundle, question: str, **kwargs):
    frame, result = answer_bundle
    return ask(
        frame,
        result.profile,
        question,
        modeling=result.modeling,
        target=result.task.target,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Rule-based answers (no LLM)
# ---------------------------------------------------------------------------

def test_overview_counts() -> None:
    answer = _ask(_bundle_churn(), "How many rows are there?")
    assert answer.kind == "overview"
    assert answer.source == "rules"
    assert "650" in answer.answer and "10" in answer.answer


def test_target_distribution() -> None:
    answer = _ask(_bundle_churn(), "What percentage of churn is Yes?")
    assert answer.kind == "target"
    assert "191" in answer.answer and "29.4%" in answer.answer
    assert answer.table and len(answer.table) == 2


def test_filter_count() -> None:
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?")
    assert answer.kind == "filter"
    assert answer.rows_matched == 191
    assert "191" in answer.answer
    assert answer.table and len(answer.table) == 10
    assert "first 10" in (answer.note or "")


def test_compound_filter_with_case_insensitive_value() -> None:
    answer = _ask(_bundle_churn(), "how many customers have churn = yes and contract_type = Two year?")
    assert answer.kind == "filter"
    assert answer.rows_matched == 12


def test_filter_rate_matches_manual_calculation() -> None:
    frame, _ = _bundle_churn()
    two_year = frame[frame["contract_type"] == "Two year"]
    expected_rate = round(100.0 * (two_year["churn"] == "Yes").sum() / len(two_year), 1)

    answer = _ask(_bundle_churn(), "What is the churn rate where contract_type = Two year?")
    assert answer.kind == "filter"
    assert answer.rows_matched == len(two_year) == 128
    assert f"{expected_rate}%" in answer.answer


def test_filter_numeric_comparison() -> None:
    frame, _ = _bundle_churn()
    mask = frame["support_calls"] > 3
    expected = int(mask.sum())
    expected_rate = round(100.0 * (frame.loc[mask, "churn"] == "Yes").sum() / expected, 1)

    answer = _ask(_bundle_churn(), "churn rate where support_calls > 3")
    assert answer.kind == "filter"
    assert answer.rows_matched == expected
    assert f"{expected_rate}%" in answer.answer


def test_filter_average_matches_manual_calculation() -> None:
    frame, _ = _bundle_churn()
    churned = frame[frame["churn"] == "Yes"]
    expected_mean = churned["monthly_charges"].mean()

    answer = _ask(_bundle_churn(), "What is the average monthly_charges where churn = Yes?")
    assert answer.kind == "filter"
    assert answer.rows_matched == 191
    assert f"{expected_mean:.3f}" in answer.answer


def test_filter_no_rows_matched() -> None:
    answer = _ask(_bundle_churn(), "How many rows where support_calls > 99?")
    assert answer.kind == "filter"
    assert answer.rows_matched == 0
    assert "No rows match" in answer.answer


def test_group_rate_matches_manual_calculation() -> None:
    frame, _ = _bundle_churn()
    group = frame[frame["contract_type"] == "Month-to-month"]
    expected_rate = round(100.0 * (group["churn"] == "Yes").sum() / len(group), 1)

    answer = _ask(_bundle_churn(), "What is the churn rate by contract_type?")
    assert answer.kind == "group"
    assert answer.table
    top = answer.table[0]
    assert top["contract_type"] == "Month-to-month"
    assert top["rate (%)"] == expected_rate
    assert top["rows"] == len(group)


def test_group_lowest_superlative() -> None:
    answer = _ask(_bundle_churn(), "which contract_type has the lowest churn rate?")
    assert answer.kind == "group"
    assert "Two year" in answer.answer
    assert "9.4%" in answer.answer


def test_group_metric_house_prices() -> None:
    answer = _ask(_bundle_house(), "Top 5 locations by average price")
    assert answer.kind == "group"
    assert answer.table and len(answer.table) <= 5
    top = answer.table[0]
    assert top["location"] == "Downtown"
    frame, _ = _bundle_house()
    expected = round(float(frame.loc[frame["location"] == "Downtown", "price"].mean()), 2)
    assert top["mean price"] == expected


def test_group_counts() -> None:
    answer = _ask(_bundle_churn(), "How many rows for each is_senior?")
    assert answer.kind == "group"
    assert answer.table and len(answer.table) == 2
    assert sum(row["rows"] for row in answer.table) == 650


def test_drivers_uses_model_importances() -> None:
    answer = _ask(_bundle_churn(), "What drives churn?")
    assert answer.kind == "drivers"
    assert "contract_type" in answer.answer
    assert "Logistic Regression" in answer.answer
    assert answer.table and answer.table[0]["feature"] == "contract_type"


def test_overall_statistic() -> None:
    answer = _ask(_bundle_churn(), "What is the median tenure_months?")
    assert answer.kind == "stat"
    assert "35.000" in answer.answer


def test_correlation() -> None:
    frame, _ = _bundle_churn()
    expected = float(frame["tenure_months"].corr(frame["monthly_charges"]))
    answer = _ask(_bundle_churn(), "what is the correlation between tenure_months and monthly_charges?")
    assert answer.kind == "stat"
    assert f"{expected:.3f}" in answer.answer


def test_quality_and_schema() -> None:
    quality = _ask(_bundle_churn(), "Which columns have missing values?")
    assert quality.kind == "quality"
    assert "total_charges" in quality.answer and "4.6%" in quality.answer

    schema = _ask(_bundle_churn(), "What columns are there?")
    assert schema.kind == "schema"
    assert schema.table and len(schema.table) == 10


def test_unrecognised_question_returns_help_without_llm() -> None:
    answer = _ask(_bundle_churn(), "how do I get better accuracy for churn?")
    assert answer.kind == "help"
    assert answer.source == "rules"
    assert "kinds of questions" in answer.answer
    assert "contract_type" in answer.answer


def test_empty_question_returns_help() -> None:
    answer = _ask(_bundle_churn(), "   ")
    assert answer.kind == "help"


def test_answer_is_json_safe() -> None:
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?")
    payload = json.dumps(answer.to_dict())
    assert json.loads(payload)["rows_matched"] == 191


def test_example_questions_are_tailored_to_dataset() -> None:
    frame, result = _bundle_churn()
    examples = example_questions(result.profile, result.task)
    assert 2 <= len(examples) <= 4
    assert len(set(examples)) == len(examples)
    joined = " ".join(examples)
    assert "churn" in joined
    assert any(column in joined for column in frame.columns)


# Module-level cached bundles (fixtures are function-scoped by default; these keep tests fast).
_CACHE: dict[str, tuple[pd.DataFrame, object]] = {}


def _bundle(name: str):
    if name not in _CACHE:
        filename = "customer_churn.csv" if name == "churn" else "house_prices.csv"
        frame = pd.read_csv(SAMPLE_DIR / filename)
        _CACHE[name] = (frame, analyze_dataframe(frame))
    return _CACHE[name]


def _bundle_churn():
    return _bundle("churn")


def _bundle_house():
    return _bundle("house")


# ---------------------------------------------------------------------------
# LLM layer
# ---------------------------------------------------------------------------

def _llm_config() -> LLMConfig:
    return LLMConfig(base_url="https://example.invalid/v1", api_key="placeholder", model="demo-model")


def test_llm_used_for_unrecognised_question(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _fake(config, system, user, timeout=None):
        captured["system"] = system
        captured["user"] = user
        return "An LLM-written answer."

    monkeypatch.setattr("datapilot.qa.chat_completion", _fake)
    answer = _ask(_bundle_churn(), "how do I get better accuracy for churn?", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "llm"
    assert answer.model == "demo-model"
    assert answer.answer == "An LLM-written answer."
    assert "Dataset facts" in captured["user"]
    assert '"dataset"' in captured["user"] and '"columns"' in captured["user"]


def test_prefer_llm_passes_computed_answer_as_hint(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _fake(config, system, user, timeout=None):
        captured["user"] = user
        return "LLM explanation of the computed answer."

    monkeypatch.setattr("datapilot.qa.chat_completion", _fake)
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?", llm=_llm_config(), prefer_llm=True)
    assert answer.source == "llm"
    assert "computed_answer" in captured["user"]
    assert "191" in captured["user"]
    assert answer.table and len(answer.table) >= 1  # the rule table is still shown


def test_llm_failure_on_unrecognised_question_falls_back_to_help(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("HTTP 401: invalid key")

    monkeypatch.setattr("datapilot.qa.chat_completion", _boom)
    answer = _ask(_bundle_churn(), "how do I get better accuracy?", llm=_llm_config())
    assert answer.kind == "help"
    assert answer.note and "LLM call failed" in answer.note
    assert "401" in answer.note


def test_llm_failure_with_prefer_llm_falls_back_to_rule_answer(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise ConnectionError("endpoint unreachable")

    monkeypatch.setattr("datapilot.qa.chat_completion", _boom)
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?", llm=_llm_config(), prefer_llm=True)
    assert answer.source == "rules"
    assert answer.rows_matched == 191
    assert answer.note and "rule-based answer" in answer.note


def test_llm_empty_reply_falls_back(monkeypatch) -> None:
    monkeypatch.setattr("datapilot.qa.chat_completion", lambda *a, **k: "   ")
    answer = _ask(_bundle_churn(), "how do I get better accuracy?", llm=_llm_config())
    assert answer.kind == "help"
    assert answer.note and "empty" in answer.note
