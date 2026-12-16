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
    assert "kinds of requests" in answer.answer
    assert "contract_type" in answer.answer
    assert "connect an LLM" in answer.answer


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


# ---------------------------------------------------------------------------
# Offline generation: charts, row listings, distributions
# ---------------------------------------------------------------------------

def test_offline_chart_for_grouped_rate_question() -> None:
    answer = _ask(_bundle_churn(), "Plot churn rate by contract_type")
    assert answer.source == "rules"
    assert answer.kind == "group"
    assert len(answer.charts) == 1
    assert answer.charts[0].startswith(b"\x89PNG\r\n\x1a\n")
    assert "no LLM" in (answer.note or "")
    payload = answer.to_dict()
    assert "charts" not in payload
    assert payload["chart_count"] == 1
    json.dumps(payload)


def test_offline_chart_for_grouped_average_question() -> None:
    answer = _ask(_bundle_churn(), "generate a chart of average monthly charges by contract type")
    assert answer.kind == "group"
    assert len(answer.charts) == 1
    assert answer.table and len(answer.table) == 3


def test_offline_histogram_for_distribution_question() -> None:
    answer = _ask(_bundle_churn(), "plot the distribution of monthly_charges")
    assert answer.kind == "stat"
    assert answer.source == "rules"
    assert "mean" in answer.answer
    assert len(answer.charts) == 1
    assert answer.charts[0].startswith(b"\x89PNG\r\n\x1a\n")


def test_top_n_listing_with_filter() -> None:
    frame, _ = _bundle_churn()
    expected = frame[frame["churn"] == "Yes"].sort_values("monthly_charges", ascending=False).head(10)

    answer = _ask(_bundle_churn(), "show me the top 10 customers by monthly_charges where churn = Yes")
    assert answer.kind == "list"
    assert answer.source == "rules"
    assert answer.rows_matched == 191
    assert answer.table and len(answer.table) == 10
    assert [row["monthly_charges"] for row in answer.table] == expected["monthly_charges"].tolist()


def test_sorted_listing_with_filter() -> None:
    answer = _ask(_bundle_churn(), "list customers with support_calls >= 5 sorted by monthly_charges")
    assert answer.kind == "list"
    assert answer.rows_matched == 24
    assert answer.table and len(answer.table) == 10
    values = [row["monthly_charges"] for row in answer.table]
    assert values == sorted(values)
    assert all(row["support_calls"] >= 5 for row in answer.table)


def test_listing_without_filter_returns_top_rows() -> None:
    answer = _ask(_bundle_churn(), "show the top 5 rows by monthly_charges")
    assert answer.kind == "list"
    assert len(answer.table or []) == 5
    values = [row["monthly_charges"] for row in answer.table]
    assert values == sorted(values, reverse=True)


def test_example_questions_include_chart_and_listing() -> None:
    _, result = _bundle_churn()
    examples = example_questions(result.profile, result.task)
    assert any(example.startswith("Plot") for example in examples)
    assert any("top 5 rows" in example for example in examples)
    assert "What drives churn?" in examples


# ---------------------------------------------------------------------------
# Camel-case columns and filters by a category value ("la-liga")
# ---------------------------------------------------------------------------

def _football_frame() -> pd.DataFrame:
    rows = [
        ("la-liga", "Alaves", "Getafe", 3, 0, "home"),
        ("la-liga", "Sevilla", "Rayo Vallecano", 2, 1, "home"),
        ("la-liga", "Santander", "Villarreal", 2, 2, "draw"),
        ("la-liga", "Espanyol", "Levante", 3, 0, "home"),
        ("la-liga", "Depor", "Elche", 1, 1, "draw"),
        ("la-liga", "Atletico", "Malaga", 2, 0, "home"),
        ("la-liga", "Rayo Vallecano", "Alaves", 1, 1, "draw"),
        ("ligue-1", "Marseille", "Strasbourg", 4, 0, "home"),
        ("premier-league", "Arsenal", "Coventry", 3, 0, "home"),
        ("la-liga", "Betis", "Sociedad", 1, 0, "home"),
        ("premier-league", "Hull", "Man United", 2, 0, "home"),
        ("la-liga", "Bilbao", "Sevilla", 1, 3, "away"),
        ("la-liga", "Real Madrid", "Rayo Vallecano", 4, 1, "home"),
        ("la-liga", "Espanyol", "Real Madrid", 1, 2, "away"),
        ("la-liga", "Barcelona", "Sociedad", None, None, None),
        ("la-liga", "Bilbao", "Betis", None, None, None),
    ]
    frame = pd.DataFrame(rows, columns=["league", "home", "away", "homeGoals", "awayGoals", "result"])
    frame["pHome"] = 0.4
    frame["pDraw"] = 0.3
    frame["pAway"] = 0.3
    return frame


def _football_bundle():
    if "football" not in _CACHE:
        frame = _football_frame()
        _CACHE["football"] = (frame, analyze_dataframe(frame))
    return _CACHE["football"]


def test_how_many_measure_for_league_value() -> None:
    answer = _ask(_football_bundle(), "how many home goals does la-liga have ?")
    assert answer.kind == "filter"
    assert answer.source == "rules"
    assert answer.rows_matched == 13
    assert "21.000" in answer.answer
    assert "`homeGoals`" in answer.answer and "`league` = 'la-liga'" in answer.answer
    assert answer.table and len(answer.table) == 10


def test_measure_for_league_value_other_phrasings() -> None:
    for question in (
        "how many home goals in la-liga?",
        "total home goals for la-liga",
        "how many home goals where league = la-liga",
        "sum of homeGoals where league = la-liga",
    ):
        answer = _ask(_football_bundle(), question)
        assert "21.000" in answer.answer, question
        assert answer.rows_matched == 13, question

    away = _ask(_football_bundle(), "how many away goals does la-liga have?")
    assert "11.000" in away.answer
    assert away.rows_matched == 13

    average = _ask(_football_bundle(), "what is the average homeGoals in la-liga?")
    assert "1.909" in average.answer
    assert average.rows_matched == 13


def test_team_measure_and_total_questions() -> None:
    home = _ask(_football_bundle(), "how many home goals did Real Madrid score?")
    assert home.rows_matched == 1
    assert "4.000" in home.answer
    assert "`home` = 'Real Madrid'" in home.answer

    total = _ask(_football_bundle(), "how many goals did Real Madrid score?")
    assert total.rows_matched == 2
    assert "6.000" in total.answer  # 4 at home + 2 away

    other_league = _ask(_football_bundle(), "how many home goals does premier-league have?")
    assert "5.000" in other_league.answer
    assert other_league.rows_matched == 2


def test_implicit_value_count_and_listing() -> None:
    count = _ask(_football_bundle(), "how many matches does la-liga have?")
    assert count.kind == "filter"
    assert count.rows_matched == 13
    assert "**13**" in count.answer

    team = _ask(_football_bundle(), "how many matches did Real Madrid play?")
    assert team.rows_matched == 2
    assert "`home` = 'Real Madrid'" in team.answer and "`away` = 'Real Madrid'" in team.answer

    listing = _ask(_football_bundle(), "show la-liga matches")
    assert listing.kind == "list"
    assert listing.rows_matched == 13
    assert listing.table and len(listing.table) == 13
    assert all(row["league"] == "la-liga" for row in listing.table)


def test_grouped_sum_with_camelcase_measure() -> None:
    answer = _ask(_football_bundle(), "total home goals by league")
    assert answer.kind == "group"
    assert answer.table
    top = answer.table[0]
    assert top["league"] == "la-liga"
    assert top["sum homeGoals"] == 21.0

    most = _ask(_football_bundle(), "which league has the most homeGoals?")
    assert most.kind == "group"
    assert "la-liga" in most.answer and "21.000" in most.answer


def test_chart_of_summed_measure_uses_sum_column() -> None:
    answer = _ask(_football_bundle(), "plot total home goals by league")
    assert answer.kind == "group"
    assert len(answer.charts) == 1
    assert answer.charts[0].startswith(b"\x89PNG\r\n\x1a\n")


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
# Data-agnostic rules: unrelated datasets with neutral column names
# ---------------------------------------------------------------------------

def _generic_bundle(key: str, frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, object]:
    if key not in _CACHE:
        _CACHE[key] = (frame, analyze_dataframe(frame, target=target))
    return _CACHE[key]


def _inventory_frame() -> pd.DataFrame:
    rows = [
        ("north", "tools", 2, 10.0, "Yes"),
        ("north", "paint", 5, 4.0, "No"),
        ("north", "tools", 1, 20.0, "Yes"),
        ("south", "tools", 7, 10.0, "No"),
        ("south", "paint", 3, 4.0, "Yes"),
        ("east", "paint", 4, 4.0, "No"),
        ("east", "tools", 6, 15.0, "Yes"),
        ("west", "garden", 2, 25.0, "No"),
    ]
    frame = pd.DataFrame(rows, columns=["region", "category", "units", "unitPrice", "expedited"])
    frame["orderValue"] = frame["units"] * frame["unitPrice"]
    return frame


def _inventory_bundle():
    return _generic_bundle("inventory", _inventory_frame(), "category")


def _weather_frame() -> pd.DataFrame:
    rows = [
        ("Paris", "winter", 12.0, 4.0, "rain"),
        ("Paris", "summer", 3.0, 24.0, "sunny"),
        ("Paris", "summer", 5.0, 26.0, "cloudy"),
        ("Tokyo", "summer", 9.0, 30.0, "rain"),
        ("Tokyo", "winter", 1.0, 8.0, "sunny"),
        ("London", "summer", 7.0, 18.0, "rain"),
        ("London", "winter", 11.0, 5.0, "cloudy"),
        ("Delhi", "summer", 2.0, 34.0, "sunny"),
    ]
    return pd.DataFrame(rows, columns=["city", "season", "rainfallMm", "tempC", "condition"])


def _weather_bundle():
    return _generic_bundle("weather", _weather_frame(), "condition")


def _membership_frame() -> pd.DataFrame:
    rows = [
        ("Plus", "north", 30, "Yes"),
        ("Plus", "north", 40, "No"),
        ("Plus", "south", 35, "Yes"),
        ("Plus", "south", 50, "Yes"),
        ("Basic", "north", 10, "No"),
        ("Basic", "south", 15, "No"),
        ("Basic", "north", 12, "Yes"),
        ("Basic", "south", 7, "No"),
        ("Basic", "south", 9, "No"),
        ("Pro", "north", 80, "Yes"),
        ("Pro", "south", 90, "Yes"),
        ("Pro", "south", 70, "No"),
        ("Plus", "north", 45, "No"),
        ("Plus", "south", 55, "Yes"),
    ]
    return pd.DataFrame(rows, columns=["plan", "region", "monthlyFee", "renewed"])


def _membership_bundle():
    return _generic_bundle("membership", _membership_frame(), "renewed")


def test_inventory_value_filters_count_sum_and_listing() -> None:
    count = _ask(_inventory_bundle(), "how many orders from north?")
    assert count.kind == "filter" and count.rows_matched == 3
    assert "`region` = 'north'" in count.answer

    total = _ask(_inventory_bundle(), "total units in north")
    assert total.kind == "filter" and total.rows_matched == 3
    assert "`units`" in total.answer and "**8.000**" in total.answer

    value = _ask(_inventory_bundle(), "total order value for north")
    assert "`orderValue`" in value.answer and "**60.000**" in value.answer

    listing = _ask(_inventory_bundle(), "show north orders")
    assert listing.kind == "list" and listing.rows_matched == 3
    assert all(row["region"] == "north" for row in listing.table or [])


def test_longer_column_name_wins_over_shorter_one_inside_it() -> None:
    # "unit price" names unitPrice; the "units" column must not be added via "unit".
    answer = _ask(_inventory_bundle(), "average unit price for north")
    assert answer.kind == "filter" and answer.rows_matched == 3
    assert "`unitPrice`" in answer.answer and "`units`" not in answer.answer
    assert "**11.333**" in answer.answer


def test_yes_no_column_question_counts_flag_rows() -> None:
    answer = _ask(_inventory_bundle(), "how many orders were expedited?")
    assert answer.kind == "overview" and answer.rows_matched == 4
    assert "`expedited` = `Yes`" in answer.answer and "50.0%" in answer.answer

    churn_frame, _ = _bundle_churn()
    seniors = int((churn_frame["is_senior"] == "Yes").sum())
    senior = _ask(_bundle_churn(), "how many customers are senior?")
    assert senior.rows_matched == seniors
    assert "`is_senior` = `Yes`" in senior.answer

    house_frame, _ = _bundle_house()
    garages = int((house_frame["has_garage"] == "Yes").sum())
    garage = _ask(_bundle_house(), "how many houses have a garage?")
    assert garage.rows_matched == garages
    assert "`has_garage` = `Yes`" in garage.answer


def test_camelcase_measures_and_boolean_values_on_weather_data() -> None:
    rain = _ask(_weather_bundle(), "total rainfall for Paris")
    assert rain.kind == "filter" and rain.rows_matched == 3
    assert "`rainfallMm`" in rain.answer and "**20.000**" in rain.answer

    temp = _ask(_weather_bundle(), "average temp in summer")
    assert temp.kind == "filter" and temp.rows_matched == 5
    assert "`tempC`" in temp.answer and "**26.400**" in temp.answer

    count = _ask(_weather_bundle(), "how many days in Paris?")
    assert count.rows_matched == 3

    # Values from two different columns are combined with AND.
    sunny = _ask(_weather_bundle(), "show sunny days in Tokyo")
    assert sunny.kind == "list" and sunny.rows_matched == 1
    assert "`city` = 'Tokyo'" in sunny.answer and "`condition` = 'sunny'" in sunny.answer

    grouped = _ask(_weather_bundle(), "which season has the highest average temp?")
    assert grouped.kind == "group" and grouped.table
    assert grouped.table[0]["season"] == "summer"
    assert abs(float(grouped.table[0]["mean tempC"]) - 26.4) < 0.01


def test_category_values_in_questions_are_not_stolen_by_measure_aliases() -> None:
    # "monthlyFee" must not claim "month" or the "Month-to-month" contract value.
    month = _ask(_bundle_churn(), "churn rate in Month-to-month")
    assert month.kind == "filter" and month.rows_matched == 345
    assert "43.5%" in month.answer

    # "pDraw" must not claim the result value "draw".
    draw = _ask(_football_bundle(), "how many matches ended in a draw?")
    assert draw.kind == "filter" and draw.rows_matched == 3
    assert "`result` = 'draw'" in draw.answer


def test_implicit_value_rate_questions() -> None:
    plus = _ask(_membership_bundle(), "what percentage of Plus customers renewed?")
    assert plus.kind == "filter" and plus.rows_matched == 6
    assert "**66.7%**" in plus.answer and "`renewed` = `Yes`" in plus.answer

    basic = _ask(_membership_bundle(), "what is the renewal rate for Basic?")
    assert basic.kind == "filter" and basic.rows_matched == 5
    assert "**20.0%**" in basic.answer

    combined = _ask(_membership_bundle(), "how many Plus customers in north?")
    assert combined.kind == "filter" and combined.rows_matched == 3
    assert "`plan` = 'Plus'" in combined.answer and "`region` = 'north'" in combined.answer

    # A class value of the target still produces the overall distribution.
    overall = _ask(_membership_bundle(), "what percentage of renewed is Yes?")
    assert overall.kind == "target" and overall.rows_matched == 14
    assert "50.0%" in overall.answer


# ---------------------------------------------------------------------------
# Generative layer (LLM writes code, DataPilot runs it locally)
# ---------------------------------------------------------------------------

def _llm_config() -> LLMConfig:
    return LLMConfig(base_url="https://example.invalid/v1", api_key="placeholder", model="demo-model")


def _json_reply(explanation: str, code: str) -> str:
    return json.dumps({"explanation": explanation, "code": code})


def test_llm_generates_table_for_unrecognised_question(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _fake(config, system, user, timeout=None):
        captured["system"] = system
        captured["user"] = user
        return _json_reply(
            "Counts customers per contract type.",
            "result = df.groupby('contract_type').size().reset_index(name='rows')",
        )

    monkeypatch.setattr("datapilot.generative.chat_completion", _fake)
    answer = _ask(_bundle_churn(), "break the customers down by contract kind", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert answer.model == "demo-model"
    assert answer.answer == "Counts customers per contract type."
    assert answer.table and len(answer.table) == 3
    assert sum(row["rows"] for row in answer.table) == 650
    assert answer.code and "groupby" in answer.code
    # The prompt carries the dataset schema, the model context and the user's request.
    assert "contract_type" in captured["system"]
    assert "model is a fitted" in captured["system"]
    assert "break the customers down by contract kind" in captured["user"]


def test_llm_generated_chart_is_captured(monkeypatch) -> None:
    code = (
        "import matplotlib.pyplot as plt\n"
        "rates = df.groupby('contract_type')['churn'].apply(lambda s: (s == 'Yes').mean() * 100)\n"
        "fig, ax = plt.subplots(figsize=(6, 3))\n"
        "ax.bar(rates.index, rates.values)\n"
        "ax.set_title('Churn rate by contract type')\n"
        "result = rates.reset_index()\n"
    )
    monkeypatch.setattr(
        "datapilot.generative.chat_completion",
        lambda *a, **k: _json_reply("Charts churn rate per contract type.", code),
    )
    answer = _ask(_bundle_churn(), "make a custom revenue picture (charges times tenure)", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert len(answer.charts) == 1
    assert answer.charts[0].startswith(b"\x89PNG\r\n\x1a\n")
    assert answer.table and len(answer.table) == 3
    assert "1 chart(s)" in (answer.note or "")
    payload = answer.to_dict()
    assert "charts" not in payload and payload["chart_count"] == 1
    json.dumps(payload)


def test_llm_code_is_repaired_after_an_error(monkeypatch) -> None:
    calls: list[str] = []

    def _fake(config, system, user, timeout=None):
        calls.append(user)
        if len(calls) == 1:
            return _json_reply("First try.", "result = df['no_such_column'].mean()")
        return _json_reply(
            "Adds a derived column and shows the average.",
            "df['tenure_years'] = df['tenure_months'] / 12\nresult = df[['tenure_months', 'tenure_years']].head(5)",
        )

    monkeypatch.setattr("datapilot.generative.chat_completion", _fake)
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert len(calls) == 2
    assert "KeyError" in calls[1]  # the failing error is sent back to the LLM
    assert answer.table and len(answer.table) == 5
    first = answer.table[0]
    assert "tenure_years" in first
    assert abs(first["tenure_years"] - first["tenure_months"] / 12) < 0.001


def test_llm_code_that_keeps_failing_reports_the_error(monkeypatch) -> None:
    monkeypatch.setattr(
        "datapilot.generative.chat_completion",
        lambda *a, **k: _json_reply("Broken.", "result = df['still_missing'].sum()"),
    )
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert answer.table is None
    assert answer.note and "Code execution error" in answer.note
    assert "KeyError" in answer.note


def test_llm_forbidden_code_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        "datapilot.generative.chat_completion",
        lambda *a, **k: _json_reply("Reads files.", "import os\nresult = os.listdir('.')"),
    )
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.note and "not allowed" in answer.note
    assert answer.charts == []


def test_llm_can_predict_with_the_fitted_model(monkeypatch) -> None:
    code = (
        "row = pd.DataFrame([{\n"
        "    'tenure_months': 5, 'monthly_charges': 90.0, 'total_charges': 450.0,\n"
        "    'contract_type': 'Month-to-month', 'payment_method': 'Electronic check',\n"
        "    'support_calls': 2, 'is_senior': 0,\n"
        "}])\n"
        "proba = model.predict_proba(row)[0]\n"
        "result = {str(label): round(float(p) * 100, 1) for label, p in zip(model.classes_, proba)}\n"
    )
    monkeypatch.setattr(
        "datapilot.generative.chat_completion",
        lambda *a, **k: _json_reply("Predicts churn probability for that customer.", code),
    )
    answer = _ask(
        _bundle_churn(),
        "predict churn for a customer with tenure 5, monthly charges 90, month-to-month",
        llm=_llm_config(),
    )
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert answer.note is None
    assert answer.table and len(answer.table) == 1
    assert set(answer.table[0]) == {"No", "Yes"}
    assert abs(sum(float(v) for v in answer.table[0].values()) - 100.0) < 1.0


def test_llm_plain_text_reply_is_returned_as_an_explanation(monkeypatch) -> None:
    monkeypatch.setattr(
        "datapilot.generative.chat_completion",
        lambda *a, **k: "Try adding interaction features to improve accuracy.",
    )
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.source == "llm"
    assert answer.kind == "llm"
    assert "interaction features" in answer.answer
    assert answer.code is None


def test_history_is_sent_to_the_llm(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _fake(config, system, user, timeout=None):
        captured["system"] = system
        return _json_reply("Shows a few rows.", "result = df.head(3)")

    monkeypatch.setattr("datapilot.generative.chat_completion", _fake)
    frame, result = _bundle_churn()
    earlier = ask(
        frame,
        result.profile,
        "How many rows where churn = Yes?",
        modeling=result.modeling,
        target=result.task.target,
    )
    answer = ask(
        frame,
        result.profile,
        "create a new column tenure_years = tenure_months / 12",
        modeling=result.modeling,
        target=result.task.target,
        llm=_llm_config(),
        history=[earlier],
    )
    assert answer.source == "llm"
    assert "Earlier question: How many rows where churn = Yes?" in captured["system"]
    assert answer.table and len(answer.table) == 3


def test_prefer_llm_passes_computed_answer_as_context(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def _fake(config, system, user, timeout=None):
        captured["user"] = user
        return _json_reply(
            "Visualises the computed counts.",
            "result = df.assign(is_churned=df['churn'] == 'Yes').groupby('is_churned').size()",
        )

    monkeypatch.setattr("datapilot.generative.chat_completion", _fake)
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?", llm=_llm_config(), prefer_llm=True)
    assert answer.source == "llm"
    assert answer.kind == "code"
    assert "Rule-engine result" in captured["user"]
    assert "191" in captured["user"]
    assert answer.table and len(answer.table) == 2


def test_llm_failure_on_unrecognised_question_falls_back_to_help(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise RuntimeError("HTTP 401: invalid key")

    monkeypatch.setattr("datapilot.generative.chat_completion", _boom)
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.kind == "help"
    assert answer.note and "LLM call failed" in answer.note
    assert "401" in answer.note
    assert "configured LLM" in answer.answer


def test_llm_failure_with_prefer_llm_falls_back_to_rule_answer(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise ConnectionError("endpoint unreachable")

    monkeypatch.setattr("datapilot.generative.chat_completion", _boom)
    answer = _ask(_bundle_churn(), "How many rows where churn = Yes?", llm=_llm_config(), prefer_llm=True)
    assert answer.source == "rules"
    assert answer.rows_matched == 191
    assert answer.note and "rule-based answer" in answer.note


def test_llm_empty_reply_falls_back(monkeypatch) -> None:
    monkeypatch.setattr("datapilot.generative.chat_completion", lambda *a, **k: "   ")
    answer = _ask(_bundle_churn(), "create a new column tenure_years = tenure_months / 12", llm=_llm_config())
    assert answer.kind == "help"
    assert answer.note and "empty" in answer.note


def test_generated_answer_returns_none_without_llm() -> None:
    from datapilot.generative import generated_answer

    frame, result = _bundle_churn()
    assert (
        generated_answer(frame, result.profile, "anything", modeling=result.modeling, llm=None) is None
    )
