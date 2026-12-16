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


# ---------------------------------------------------------------------------
# Offline breadth on neutral synthetic frames: pie/histogram charts, predictions,
# combined measures, single-row lookups, distinct entities, meta questions
# ---------------------------------------------------------------------------

def _dispatch_frame() -> pd.DataFrame:
    rows = [
        ("A1", "2026-01-05", "north", "won", 10.0, 4.0, True, "Ashford", "Brookton"),
        ("A2", "2026-01-06", "north", "lost", 12.0, 5.0, False, "Brookton", "Ashford"),
        ("A3", "2026-01-07", "south", "draw", 9.0, 3.0, True, "Ashford", "Cedar Falls"),
        ("A4", "2026-01-08", "south", "won", 14.0, 6.0, True, "Cedar Falls", "Dover"),
        ("A5", "2026-01-09", "north", "lost", 11.0, 5.0, False, "Dover", "Brookton"),
        ("A6", "2026-01-10", "south", "draw", 8.0, 2.0, True, "Brookton", "Dover"),
        ("A7", "2026-01-11", "north", "won", 15.0, 7.0, True, "Cedar Falls", "Ashford"),
        ("A8", "2026-01-12", "south", "won", None, 4.5, True, "Dover", "Cedar Falls"),
        ("A9", "2026-01-13", "north", "lost", 13.0, None, False, "Ashford", "Dover"),
        ("A10", "2026-01-14", "south", "won", 16.0, 8.0, True, "Brookton", "Cedar Falls"),
        ("A11", "2026-01-15", "north", "lost", 10.5, 4.0, False, "Dover", "Ashford"),
        ("A12", "2026-01-16", "south", "draw", 12.5, 5.5, True, "Cedar Falls", "Brookton"),
        ("A13", "2026-01-17", "north", None, None, None, None, "Ashford", "Brookton"),
        ("A14", "2026-01-18", "south", None, None, None, None, "Dover", "Cedar Falls"),
    ]
    return pd.DataFrame(
        rows,
        columns=["order", "opened", "region", "outcome", "fee", "cost", "passed", "origin", "destination"],
    )


def _dispatch_bundle():
    return _generic_bundle("dispatch", _dispatch_frame(), "outcome")


def _sales_frame() -> pd.DataFrame:
    rows = [
        ("north", 10, 5, 2),
        ("north", 20, 7, 3),
        ("south", 5, 30, 1),
        ("south", 8, 40, 4),
        ("east", 12, 12, 2),
        ("east", 15, 18, 3),
        ("west", 3, 9, 1),
        ("west", 6, 11, 2),
    ]
    return pd.DataFrame(rows, columns=["region", "onlineSales", "storeSales", "units"])


def _sales_bundle():
    return _generic_bundle("sales_ext", _sales_frame(), "units")


def test_pie_charts_are_generated_offline_for_groups_targets_and_numeric_columns() -> None:
    # "draw" is also a class value of the target; as a chart verb it must not turn
    # a group row count into a target cross-tab.
    group = _ask(_dispatch_bundle(), "draw a pie chart showing share of rows by region")
    assert group.kind == "group"
    assert group.answer.startswith("Rows by `region`")
    assert group.table and set(group.table[0]) == {"region", "rows", "share (%)"}
    assert len(group.charts) == 1 and group.charts[0].startswith(b"\x89PNG")

    target = _ask(_dispatch_bundle(), "show outcome distribution as a pie chart")
    assert target.kind == "target"
    assert target.table and len(target.table) == 3
    assert len(target.charts) == 1 and target.charts[0].startswith(b"\x89PNG")

    numeric = _ask(_dispatch_bundle(), "pie chart of fee")
    assert numeric.kind == "stat"
    assert "needs categorical values" in numeric.answer
    assert len(numeric.charts) == 1 and numeric.charts[0].startswith(b"\x89PNG")


def test_grouped_and_filtered_histograms_are_generated_offline() -> None:
    grouped = _ask(_dispatch_bundle(), "histogram of fee by region")
    assert grouped.kind == "group"
    assert "Distribution of `fee` by `region`" in grouped.answer
    assert grouped.table and {"region", "rows", "mean", "median"} <= set(grouped.table[0])
    assert len(grouped.charts) == 1 and grouped.charts[0].startswith(b"\x89PNG")

    filtered = _ask(_dispatch_bundle(), "show a histogram of fee for north")
    assert filtered.kind == "filter"
    assert filtered.rows_matched == 6 and "7 rows match" in filtered.answer
    assert "where `region` = 'north'" in filtered.answer
    assert filtered.note and "Filter applied" in filtered.note
    assert len(filtered.charts) == 1 and filtered.charts[0].startswith(b"\x89PNG")


def test_single_row_lookup_compare_least_common_and_distinct_entities() -> None:
    row = _ask(_dispatch_bundle(), "which row has the highest fee?")
    assert row.kind == "list" and row.table and len(row.table) == 1
    assert row.table[0]["fee"] == 16.0
    assert "highest `fee`" in row.answer

    value = _ask(_dispatch_bundle(), "what is the highest fee?")
    assert value.kind == "stat" and "16.000" in value.answer

    compared = _ask(_dispatch_bundle(), "compare fee and cost")
    assert compared.kind == "stat"
    assert compared.table and [r["metric"] for r in compared.table][:3] == ["rows", "mean", "median"]
    assert "`fee`" in compared.answer and "`cost`" in compared.answer

    least = _ask(_dispatch_bundle(), "least common outcome")
    assert least.kind == "stat" and "Least common: **draw**" in least.answer

    cities = _ask(_dispatch_bundle(), "how many unique cities?")
    assert cities.kind == "overview"
    assert "`origin`" in cities.answer and "`destination`" in cities.answer
    assert "**4**" in cities.answer

    rows = _ask(_dispatch_bundle(), "how many rows are there?")
    assert rows.kind == "overview" and "**14**" in rows.answer

    by_region = _ask(_dispatch_bundle(), "how many rows in each region?")
    assert by_region.kind == "group" and "Rows by `region`" in by_region.answer


def test_combined_measure_statistics_and_top_grouping() -> None:
    combined = _ask(_sales_bundle(), "average number of sales per row")
    assert combined.kind == "stat"
    assert "`onlineSales` + `storeSales`" in combined.answer and "26.375" in combined.answer

    total = _ask(_sales_bundle(), "total sales")
    assert total.kind == "stat" and "211.00" in total.answer

    compared = _ask(_sales_bundle(), "compare online sales and store sales")
    assert compared.kind == "stat"
    assert compared.table and "onlineSales" in compared.table[0] and "storeSales" in compared.table[0]

    row = _ask(_sales_bundle(), "which row has the highest total sales?")
    assert row.kind == "list" and row.table and len(row.table) == 1
    assert row.table[0]["region"] == "south"
    assert "48.000" in row.answer

    grouped = _ask(_sales_bundle(), "top 2 regions by sales")
    assert grouped.kind == "group"
    assert "Sum `onlineSales + storeSales` by `region`" in grouped.answer
    assert grouped.table and grouped.table[0]["region"] == "south"
    assert grouped.table[0]["rows"] == 2

    average = _ask(_sales_bundle(), "top 2 regions by average sales")
    assert average.kind == "group" and "Average `onlineSales + storeSales`" in average.answer

    rows = _ask(_sales_bundle(), "top 2 rows by onlineSales")
    assert rows.kind == "list" and rows.table and len(rows.table) == 2


def test_missing_future_date_target_and_summary_questions() -> None:
    missing = _ask(_dispatch_bundle(), "show rows with missing fee")
    assert missing.kind == "list" and missing.rows_matched == 3
    assert "missing values in `fee`" in missing.answer

    future = _ask(_dispatch_bundle(), "show future rows")
    assert future.kind == "list" and future.rows_matched == 2
    assert "`outcome` is blank" in future.answer

    dates = _ask(_dispatch_bundle(), "what is the date range?")
    assert dates.kind == "stat" and dates.table
    assert "2026-01-05" in dates.answer and "2026-01-18" in dates.answer

    target = _ask(_dispatch_bundle(), "what is the target?")
    assert target.kind == "overview"
    assert "`outcome`" in target.answer and "classification" in target.answer

    summary = _ask(_dispatch_bundle(), "summarize the dataset")
    assert summary.kind == "overview" and "**14**" in summary.answer


def test_offline_predictions_classification_regression_whatif_and_fuzzy_names() -> None:
    simple = _ask(_dispatch_bundle(), "predict outcome for Ashford vs Cedar Falls")
    assert simple.source == "rules" and simple.kind == "prediction"
    assert "Predicted `outcome`" in simple.answer
    assert simple.table and len(simple.table) == 1
    assert simple.table[0]["prediction"] in {"won", "lost", "draw"}
    assert simple.note and "Random Forest" in simple.note

    fuzzy = _ask(_dispatch_bundle(), "predict outcome for Cedar Falls City vs Brookton")
    assert fuzzy.kind == "prediction" and fuzzy.table
    assert fuzzy.table[0]["origin"] == "Cedar Falls"
    assert fuzzy.table[0]["destination"] == "Brookton"

    what_if = _ask(_dispatch_bundle(), "what if cost is 25 for Ashford vs Brookton")
    assert what_if.kind == "prediction" and what_if.table
    assert what_if.table[0]["cost"] == 25.0
    assert what_if.note and "Request values" in what_if.note

    regression = _ask(_dispatch_bundle(), "predict fee for Ashford vs Brookton")
    assert regression.kind == "prediction" and "Predicted `fee`" in regression.answer
    assert regression.table and isinstance(regression.table[0]["prediction"], (int, float))

    all_future = _ask(_dispatch_bundle(), "predict all future outcomes")
    assert all_future.kind == "prediction" and all_future.rows_matched == 2

    one_future = _ask(_dispatch_bundle(), "predict outcome for an upcoming row")
    assert one_future.kind == "prediction" and one_future.rows_matched == 1
    assert one_future.note and "next unresolved row" in one_future.note


def test_flag_questions_about_existing_predictions_are_not_routed_to_prediction() -> None:
    flag = _ask(_dispatch_bundle(), "prediction accuracy by region")
    assert flag.kind == "group" and "`passed`" in flag.answer and "rate (%)" in flag.table[0]

    wrong = _ask(_dispatch_bundle(), "show incorrect predictions")
    assert wrong.kind == "list" and wrong.rows_matched == 4


def test_example_questions_prefer_low_cardinality_groups() -> None:
    frame, result = _dispatch_bundle()
    examples = example_questions(result.profile, result.task)
    assert 2 <= len(examples) <= 4
    joined = " ".join(examples)
    assert "opened" not in joined and "order" not in joined
    assert any(col in joined for col in ("region", "origin", "destination", "passed"))
