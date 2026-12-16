"""Ask DataPilot: natural-language questions about a dataset.

Three layers:

1. **Rule-based engine (always available, offline).** Parses common questions —
   filters, averages/medians/ratios, group-bys and rates, top-N listings,
   charts, value counts, feature importance, data-quality checks — and computes
   the answer directly with pandas. Nothing leaves the machine.
2. **Generative layer (optional LLM).** Questions the rules cannot handle (or
   every question, when the user prefers it) are turned by the LLM into
   Python/pandas/matplotlib code that DataPilot executes locally on the real
   dataset, returning generated tables and charts (see ``generative.py``).
3. **Offline help.** Without an LLM, unrecognised questions get a list of
   supported question patterns.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pandas.api.types import is_numeric_dtype  # noqa: E402

from .insights import LLMConfig, llm_config_from_env
from .modeling import ModelingResult
from .pipeline import normalize_columns
from .profiling import DatasetProfile
from .task import TaskSpec

_HELP_KIND = "help"
_CHART_WORDS = (
    r"\b(plot|plots|chart|charts|graph|graphs|visuali[sz]e|visuali[sz]ation|histogram|hist|"
    r"distribution|distributions|scatter|barplot|bar plot|pie chart|pie|line chart|donut chart|"
    r"doughnut chart|heatmap)\b"
    r"|\bdraw\s+(?:me\s+)?(?:a|an|the)?\s*(?:chart|plot|graph|histogram|bar|pie|line|scatter|box|donut|doughnut)\b"
)
_FLAG_RATE_WORDS = r"\b(rate|rates|share|percentage|percent|proportion|accuracy)\b"
_FLAG_WORDS = (
    r"\b(accuracy|accurate|correct|correctly|incorrect|incorrectly|wrong|right|"
    r"pass(?:ed|es|ing)?|fail(?:ed|s|ing|ure)?|success(?:ful|fully)?|succeeded|passed|missed?|"
    r"true|false)\b"
)
_FLAG_INDICATOR_WORDS = (
    "accuracy", "accurate", "accurate", "correct", "correctly", "right", "pass", "passed",
    "success", "successful", "succeeded", "valid", "verified", "approved", "positive",
)
_FLAG_NEGATIVE_WORDS = r"\b(incorrect|incorrectly|wrong|fail(?:ed|s|ing|ure)?|false|missed?|not correct|isn't correct|aren't correct)\b"
_FLAG_POSITIVE_WORDS = r"\b(correct|correctly|accurate|accuracy|pass(?:ed|es)?|success(?:ful)?|succeeded|true|right)\b"
_OUTCOME_WORDS = r"\b(wins?|won|loss(?:es)?|lost|draws?|drawn|ties?|victory|victories|defeats?|outcomes?)\b"


@dataclass
class QAAnswer:
    question: str
    answer: str
    # filter | group | stat | quality | schema | drivers | target | overview | list | code | llm | help
    kind: str = "help"
    source: str = "rules"  # "rules" | "llm"
    model: str | None = None
    table: list[dict[str, Any]] | None = None
    rows_matched: int | None = None
    note: str | None = None
    code: str | None = None  # Python code that produced a generated answer
    charts: list[bytes] = field(default_factory=list, repr=False)  # PNG images

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        charts = data.pop("charts", []) or []
        data["chart_count"] = len(charts)
        return data


@dataclass
class Condition:
    column: str
    op: str  # "=" | "!=" | ">" | ">=" | "<" | "<="
    value: Any


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _m(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.I) is not None


def _num(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if pd.isna(number):
        return "n/a"
    magnitude = abs(number)
    if magnitude >= 1000:
        return f"{number:,.2f}"
    return f"{number:.{digits}f}"


def _fmt_score(value: float | None) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def _to_builtin(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            return None
        return value
    return str(value)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [str(c) for c in frame.columns]
    out: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False, name=None):
        out.append({col: _to_builtin(val) for col, val in zip(columns, row)})
    return out


_AGG_LABELS = {
    "mean": "Average",
    "median": "Median",
    "sum": "Sum",
    "max": "Maximum",
    "min": "Minimum",
    "std": "Std. dev.",
}
_AGG_PATTERNS = [
    ("mean", r"\b(average|avg|mean|typical)\b"),
    ("median", r"\bmedian\b"),
    ("sum", r"\b(sum|total)\b"),
    ("max", r"\b(max|maximum|highest|largest|peak)\b"),
    ("min", r"\b(min|minimum|lowest|smallest|cheapest)\b"),
    ("std", r"\b(std|standard deviation)\b"),
]
_STAT_AGGS = ("mean", "median", "sum", "max", "min", "std")
_RATE_WORDS = r"\b(rate|rates|share|percentage|percent|proportion|%)\b"
_FILTER_CLAUSE_RE = re.compile(
    r"(?:\b(?:where|with|having|if|whose|whose|for(?!\s+each))\b"
    r"|\b(?:rows?|customers?|records?|entries|people|items|observations?|ones?)\s+(?:that\s+)?(?:have|has|with)\b)\s*(.+)",
    re.I,
)
_GROUP_MARK_RE = re.compile(
    r"\b(?:by|per|for\s+each|for\s+every|in\s+each|within\s+each|within|across(?:\s+each)?"
    r"|grouped\s+by|split\s+by|broken\s+down\s+by)\b",
    re.I,
)


def _norm(text: str) -> str:
    """Lower-case text reduced to space-separated alphanumerics, padded with spaces."""
    return " " + re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip() + " "


def _column_variants(columns: list[str]) -> list[tuple[str, str]]:
    """Map normalized, singular/plural name variants onto the real column names.

    Both the raw form and a camelCase-split form are included, so a column named
    ``homeGoals`` can be found from "homeGoals", "homegoals" or "home goals".
    """
    variants: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for col in columns:
        raw = str(col).strip()
        split_case = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw)
        bases: list[str] = []
        for form in (raw, split_case):
            base = re.sub(r"[^a-z0-9]+", " ", form.lower()).strip()
            if base and base not in bases:
                bases.append(base)
        candidates: set[str] = set()
        for base in bases:
            candidates.add(base)
            if len(base) > 3 and base.endswith("s"):
                candidates.add(base[:-1])
            elif len(base) > 2:
                candidates.add(base + "s")
        for cand in candidates:
            key = (cand, str(col))
            if cand and key not in seen:
                seen.add(key)
                variants.append(key)
    variants.sort(key=lambda item: len(item[0]), reverse=True)
    return variants


def _find_column(
    text: str,
    variants: list[tuple[str, str]],
    allowed: set[str] | None = None,
    exclude: set[str] | None = None,
) -> str | None:
    padded = _norm(text)
    for variant, col in variants:
        if allowed is not None and col not in allowed:
            continue
        if exclude and col in exclude:
            continue
        if f" {variant} " in padded:
            return col
    return None


def _find_columns_in_order(
    text: str,
    variants: list[tuple[str, str]],
    allowed: set[str] | None = None,
) -> list[str]:
    """All columns mentioned in ``text``, ordered by where they first appear.

    A shorter name inside a longer matched name is ignored, so "unit" does not
    add the ``units`` column when the text says "unit price" (``unitPrice``).
    """
    padded = _norm(text)
    hits: list[tuple[int, int, str]] = []
    for variant, col in variants:
        if allowed is not None and col not in allowed:
            continue
        needle = f" {variant} "
        start = 0
        while True:
            pos = padded.find(needle, start)
            if pos == -1:
                break
            hits.append((pos, pos + len(needle), col))
            start = pos + 1
    spans: list[tuple[int, int, str]] = []
    for hit in hits:
        covered = any(
            other is not hit
            and other[0] <= hit[0]
            and hit[1] <= other[1]
            and (other[1] - other[0]) > (hit[1] - hit[0])
            for other in hits
        )
        if not covered:
            spans.append(hit)
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
    ordered: list[str] = []
    for _, _, col in spans:
        if col not in ordered:
            ordered.append(col)
    return ordered


def _detect_agg(text: str) -> str | None:
    for agg, pattern in _AGG_PATTERNS:
        if re.search(pattern, text, flags=re.I):
            return agg
    return None


def _sort_direction(text: str, default_asc: bool = False) -> tuple[bool, bool]:
    """Return (ascending, explicit) based on superlative words in the question."""
    asc = _m(text, r"\b(lowest|smallest|least|bottom|cheapest|minimum|min|worst|ascending)\b")
    desc = _m(text, r"\b(highest|largest|most|top|maximum|max|best|peak|descending)\b")
    if asc and not desc:
        return True, True
    if desc and not asc:
        return False, True
    return default_asc, False


def _requested_n(text: str) -> int | None:
    match = re.search(r"\b(?:top|bottom|first|last)\s+(\d+)\b", text, flags=re.I) or re.search(
        r"\b(\d+)\s+(?:most|least|highest|lowest|best|worst)\b", text, flags=re.I
    )
    if match:
        return max(1, min(int(match.group(1)), 50))
    return None


# ---------------------------------------------------------------------------
# Filter parsing and evaluation
# ---------------------------------------------------------------------------

def _coerce_value(raw: str, series: pd.Series) -> Any:
    text = str(raw).strip().strip("?.!").strip().strip("'\"")
    numeric = pd.to_numeric(pd.Series([text]), errors="coerce").iloc[0]
    if not pd.isna(numeric) and is_numeric_dtype(series):
        number = float(numeric)
        return int(number) if number.is_integer() else number
    if not is_numeric_dtype(series):
        values = series.dropna().astype(str).str.strip()
        hits = values[values.str.lower() == text.lower()]
        if len(hits):
            return str(hits.iloc[0])
    return text


def _parse_conditions(
    clause: str, data: pd.DataFrame, variants: list[tuple[str, str]]
) -> list[Condition] | None:
    text = clause.strip().rstrip("?.! ")
    pieces = re.split(r"\s*(?:,|\band\b|&)\s*", text, flags=re.I)
    conditions: list[Condition] = []
    for piece in pieces:
        piece = piece.strip().rstrip("?.!")
        if not piece:
            continue
        col = _find_column(piece, variants)
        if col is None:
            return None
        op_match = re.search(r"(>=|<=|!=|==|=|>|<)", piece)
        if not op_match:
            return None
        op = {"==": "=", "=": "="}.get(op_match.group(1), op_match.group(1))
        raw_value = piece[op_match.end():].strip()
        raw_value = re.sub(
            r"\s+(?:rows?|records?|entries|people|customers?|items?)\s*$", "", raw_value, flags=re.I
        )
        raw_value = raw_value.strip().strip("'\"")
        if not raw_value:
            return None
        conditions.append(Condition(col, op, _coerce_value(raw_value, data[col])))
    return conditions or None


def _apply_conditions(data: pd.DataFrame, conditions: list[Condition]) -> pd.Series | None:
    mask = pd.Series(True, index=data.index)
    for cond in conditions:
        series = data[cond.column]
        numeric = pd.to_numeric(series, errors="coerce")
        if cond.op in (">", ">=", "<", "<="):
            bound = pd.to_numeric(pd.Series([cond.value]), errors="coerce").iloc[0]
            if pd.isna(bound):
                return None
            if cond.op == ">":
                mask &= numeric > bound
            elif cond.op == ">=":
                mask &= numeric >= bound
            elif cond.op == "<":
                mask &= numeric < bound
            else:
                mask &= numeric <= bound
            continue

        # Equality / inequality: compare numerically when both sides are numbers.
        target_numeric = pd.to_numeric(pd.Series([cond.value]), errors="coerce").iloc[0]
        if is_numeric_dtype(series) and not pd.isna(target_numeric):
            equal = numeric == float(target_numeric)
        else:
            left = series.astype(str).str.strip().str.lower()
            right = str(cond.value).strip().lower()
            equal = (left == right) & series.notna()
        if cond.op == "=":
            mask &= equal
        else:
            mask &= ~equal & series.notna()
    return mask.fillna(False)


def _describe_conditions(conditions: list[Condition]) -> str:
    parts = []
    for cond in conditions:
        value = f"'{cond.value}'" if isinstance(cond.value, str) else f"{cond.value}"
        parts.append(f"`{cond.column}` {cond.op} {value}")
    return " and ".join(parts)


# ---------------------------------------------------------------------------
# Implicit value filters ("... la-liga ..." without a "where" clause)
# ---------------------------------------------------------------------------

# Values too common in ordinary questions ("is churn = yes?", "no missing values")
# to be treated as an implicit filter unless the user writes an explicit condition.
_IMPLICIT_STOP_VALUES = {
    "yes", "no", "true", "false", "none", "null", "nan", "unknown", "na", "other",
}
_CHART_WORDS_RE = re.compile(
    r"\b(plot|plots|chart|charts|graph|graphs|histogram|hist|visuali[sz]e|pie|donut|doughnut)\b"
    r"|\bdraw\s+(?:me\s+)?(?:a|an|the)?\s*(?:chart|plot|graph|histogram|bar|pie|line|scatter|box)\b",
    re.I,
)
_COUNT_PHRASE_RE = re.compile(
    r"\b(?:how many|number of|count(?: of)?|count the)\s+(?:[a-z0-9-]+\s+){0,2}"
    r"(rows?|records?|entries|matches?|games?|players?|customers?|users?|items?|orders?|"
    r"observations?|people|teams?|students?|patients?|cases?|events?|transactions?|samples?)\b",
    re.I,
)
_LISTING_WORDS = r"\b(show|list|display|find|filter|see|give me|rows?|matches?|games?|records?)\b"


def _camel_words(name: Any) -> list[str]:
    """Words of a column name, splitting camelCase: ``homeGoals`` -> [home, goals]."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _name_words(name: Any) -> set[str]:
    """Stemmed words of a column name, split on camelCase and separators."""
    return {_stem(word) for word in _camel_words(name)}


def _name_linked(measure: str, column: str) -> bool:
    """True when two column names share a word (``homeGoals`` and ``home``)."""
    return bool(_name_words(measure) & _name_words(column))


_GENERIC_MEASURE_WORDS = {
    "total", "average", "avg", "mean", "sum", "min", "max", "minimum", "maximum",
    "count", "counts", "id", "ids", "no", "num", "number", "code", "key", "index",
    "rate", "ratio", "pct", "percent", "percentage",
}


def _measure_aliases(
    columns: list[str], numeric_cols: set[str], reserved_stems: set[str] | None = None
) -> list[tuple[str, str]]:
    """Short aliases that let ordinary words find numeric measure columns.

    ``rainfallMm`` -> "rainfall", ``unitPrice`` -> "price", ``homeGoals`` -> "goals".
    A word is only used as an alias when it is not part of a non-numeric column's
    name (so "home" never aliases ``homeGoals`` when a ``home`` column exists) and
    not a word in a category value (so "draw" or "month" stay filter values). Head
    nouns shared by several numeric columns (``openPrice``/``closePrice`` ->
    "price") map to each of them; the caller decides whether that is ambiguous.
    """
    reserved = {_stem(word) for word in (reserved_stems or set())}
    words_by_col: dict[str, set[str]] = {str(col): _name_words(col) for col in columns}
    claimed_by_other_kinds: set[str] = set()
    for col, words in words_by_col.items():
        if col not in numeric_cols:
            claimed_by_other_kinds |= words

    aliases: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(word: str, col: str) -> None:
        forms = [word]
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            forms.append(word[:-1])
        elif len(word) >= 3:
            forms.append(word + "s")
        for form in forms:
            key = (form, col)
            if key not in seen:
                seen.add(key)
                aliases.append(key)

    for col in sorted(numeric_cols):
        raw_words = _camel_words(col)
        if len(raw_words) < 2:
            continue
        for index, word in enumerate(raw_words):
            if len(word) < 3 or word.isdigit() or word in _GENERIC_MEASURE_WORDS:
                continue
            stemmed = _stem(word)
            if stemmed in reserved:
                continue
            owners = {name for name, words in words_by_col.items() if stemmed in words}
            if index == len(raw_words) - 1:
                if stemmed not in claimed_by_other_kinds:
                    _add(word, col)
            elif owners == {col}:
                _add(word, col)
    aliases.sort(key=lambda item: len(item[0]), reverse=True)
    return aliases


_FLAG_PREFIX_WORDS = {"has", "have", "is", "are", "was", "were", "with", "flag"}


def _flag_aliases(
    columns: list[str],
    data: pd.DataFrame,
    profile: DatasetProfile,
    reserved_stems: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Aliases for Yes/No flag columns: ``has_garage`` -> "garage", ``is_senior`` -> "senior".

    Lets "how many houses have a garage?" or "how many customers are senior?" find the
    flag column even though the question does not use its exact header.
    """
    reserved = {_stem(word) for word in (reserved_stems or set())}
    words_by_col = {str(col): _name_words(col) for col in columns}
    aliases: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for col_profile in profile.columns:
        name = col_profile.name
        if col_profile.role in ("numeric", "datetime", "text", "id") or name not in data.columns:
            continue
        values = data[name].dropna().astype(str).str.strip()
        lowered = {value.lower() for value in values.unique()}
        if len(lowered) != 2 or not (
            {"yes", "no"} <= lowered or {"true", "false"} <= lowered or {"1", "0"} <= lowered
        ):
            continue
        for word in _camel_words(name):
            if len(word) < 3 or word.isdigit() or word in _GENERIC_MEASURE_WORDS:
                continue
            if word in _FLAG_PREFIX_WORDS:
                continue
            stemmed = _stem(word)
            if stemmed in reserved:
                continue
            owners = {col for col, words in words_by_col.items() if stemmed in words}
            if owners != {name}:
                continue
            forms = [word]
            if word.endswith("s") and not word.endswith("ss"):
                forms.append(word[:-1])
            else:
                forms.append(word + "s")
            for form in forms:
                if (form, name) not in seen:
                    seen.add((form, name))
                    aliases.append((form, name))
    aliases.sort(key=lambda item: len(item[0]), reverse=True)
    return aliases


def _value_phrase_forms(phrase: str) -> list[str]:
    """Plural/singular forms of a single-word category value: draw -> draws, draws -> draw."""
    forms = [phrase]
    if " " not in phrase and len(phrase) > 3 and not phrase.isdigit():
        if phrase.endswith("s") and not phrase.endswith("ss"):
            forms.append(phrase[:-1])
        else:
            forms.append(phrase + "s")
    return forms


def _find_value_matches(
    padded: str, data: pd.DataFrame, profile: DatasetProfile
) -> list[tuple[str, list[str]]]:
    """Categorical values mentioned in the padded question, longest phrases first."""
    roles = {str(c.name): c.role for c in profile.columns}
    groups: dict[str, list[str]] = {}
    for raw_col in data.columns:
        col = str(raw_col)
        if roles.get(col) in {"numeric", "datetime", "text", "id"}:
            continue
        series = data[col].dropna()
        if series.empty:
            continue
        values = series.astype(str).str.strip()
        if values.nunique() > 150:
            continue
        seen: set[str] = set()
        for value in values.unique():
            phrase = _norm(value).strip()
            if len(phrase) < 3 or phrase in seen or phrase in _IMPLICIT_STOP_VALUES:
                continue
            seen.add(phrase)
            for form in _value_phrase_forms(phrase):
                if f" {form} " in padded:
                    cols = groups.setdefault(form, [])
                    if col not in cols:
                        cols.append(col)
    ordered = sorted(groups.items(), key=lambda item: len(item[0]), reverse=True)
    picked: list[tuple[str, list[str]]] = []
    for phrase, cols in ordered:
        if any(f" {phrase} " in f" {longer} " for longer, _ in picked):
            continue
        picked.append((phrase, cols))
    return picked


_VALUE_WORD_CONTEXT = (
    r"(?:wins?|won|loss(?:es)?|lost|draws?|drawn|ties?|victory|victories|defeats?|"
    r"rate|rates|percentage|percent|share|proportion|accuracy|correct|incorrect)"
)


def _value_matches(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
    exclude_columns: set[str],
) -> list[tuple[str, list[str]]]:
    """Value mentions in a question, ignoring column-name phrases (e.g. "home goals").

    A word is kept when it is itself a category value in an outcome/rate phrase
    ("home wins", "draw rate"), so "how many home matches did X play?" still finds
    the ``home`` column while "home win rate" still finds the class value.
    """
    padded = _norm(question)
    present = {phrase for phrase, _ in _find_value_matches(padded, data, profile)}
    for variant, col in variants:
        if variant not in present:
            continue
        if col in exclude_columns:
            # Numeric measure names ("home goals" -> homeGoals) are never filters.
            padded = padded.replace(f" {variant} ", " ")
            continue
        keep = re.search(rf"\b{re.escape(variant)}\s+{_VALUE_WORD_CONTEXT}\b", question, flags=re.I)
        if not keep:
            padded = padded.replace(f" {variant} ", " ")
    padded = " " + re.sub(r"\s+", " ", padded).strip() + " "
    return _find_value_matches(padded, data, profile)


def _actual_category_value(data: pd.DataFrame, col: str, phrase: str) -> str:
    for value in data[col].dropna().astype(str).str.strip().unique():
        actual = _norm(value).strip()
        if actual == phrase or phrase in _value_phrase_forms(actual):
            return str(value)
    return phrase


def _restrict_matches_by_column_scope(
    question: str, matches: list[tuple[str, list[str]]], data: pd.DataFrame
) -> list[tuple[str, list[str]]]:
    """Narrow team/entity matches when a column-name modifier scopes the rows.

    "home matches for Real Madrid" restricts the Real Madrid match (usually
    ``home`` OR ``away``) to the ``home`` column. Column names are discovered
    from the data, not hard-coded.
    """
    ql = question.lower()
    scoped: str | None = None
    for raw_col in data.columns:
        col = str(raw_col)
        words = _camel_words(col)
        if len(words) != 1 or len(col) < 3:
            continue
        if re.search(
            rf"\b{re.escape(col.lower())}\s+(?:matches|games|fixtures|rows|records|events|orders|visits|sessions)\b",
            ql,
        ):
            scoped = col
            break
    if scoped is None:
        return matches
    out: list[tuple[str, list[str]]] = []
    for phrase, cols in matches:
        if len(cols) > 1 and scoped in cols and phrase != _norm(scoped).strip():
            out.append((phrase, [scoped]))
        else:
            out.append((phrase, cols))
    return out


def _reduce_target_value_matches(
    matches: list[tuple[str, list[str]]],
    target_name: str | None,
    question: str,
) -> list[tuple[str, list[str]]]:
    """When a value is both the target class and another column's value, use the target.

    "home wins" / "draw rate" refer to the target's ``home``/``draw`` class even
    if a second column (e.g. a prediction pick) also stores ``home``.
    """
    if target_name is None:
        return matches
    ql = question.lower()
    if not (_m(ql, _OUTCOME_WORDS) or _m(ql, _RATE_WORDS) or _m(ql, _FLAG_RATE_WORDS)):
        return matches
    out: list[tuple[str, list[str]]] = []
    for phrase, cols in matches:
        if target_name in cols and len(cols) > 1:
            out.append((phrase, [target_name]))
        else:
            out.append((phrase, cols))
    return out


def _measure_columns(
    question: str,
    numeric_cols: set[str],
    variants: list[tuple[str, str]],
    aliases: list[tuple[str, str]] | tuple[()] = (),
) -> list[str]:
    """Numeric columns the question appears to measure.

    Full column names win (including camelCase, e.g. "home goals" -> ``homeGoals``);
    otherwise shorter measure aliases built by :func:`_measure_aliases` are used
    ("price" -> ``unitPrice``, "goals" -> ``homeGoals`` and ``awayGoals``).
    """
    mentioned = _find_columns_in_order(question, variants, allowed=numeric_cols)
    if mentioned:
        return mentioned
    return _find_columns_in_order(question, list(aliases), allowed=numeric_cols)


def _value_condition_mask(
    data: pd.DataFrame, matches: list[tuple[str, list[str]]]
) -> tuple[pd.Series | None, str]:
    """Row mask for mentioned values: OR within one category column, AND across categories."""
    combined: pd.Series | None = None
    desc_parts: list[str] = []
    for phrase, cols in matches:
        group_mask: pd.Series | None = None
        descs: list[str] = []
        for col in cols:
            cond = Condition(col, "=", _actual_category_value(data, col, phrase))
            mask = _apply_conditions(data, [cond])
            if mask is None:
                continue
            group_mask = mask if group_mask is None else (group_mask | mask)
            desc = _describe_conditions([cond])
            if desc not in descs:
                descs.append(desc)
        if group_mask is None:
            return None, ""
        combined = group_mask if combined is None else (combined & group_mask)
        part = " or ".join(descs)
        desc_parts.append(f"({part})" if len(descs) > 1 else part)
    if combined is None:
        return None, ""
    return combined, " and ".join(desc_parts)


def _pair_measure_columns(
    measure_cols: list[str], matches: list[tuple[str, list[str]]]
) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    """Match each measure to the value columns its filters should apply to.

    When the mentioned value lives in several columns, a measure only uses the
    columns whose names share a word with it: ``homeGoals`` with ``home`` and
    ``awayGoals`` with ``away`` when a team name appears in both. Values stored in
    a single column (a league, a grade, a city) apply to every measure.
    """
    pairings: list[tuple[str, list[tuple[str, list[str]]]]] = []
    for measure in measure_cols:
        applied: list[tuple[str, list[str]]] = []
        usable = True
        for phrase, cols in matches:
            if len(cols) == 1:
                applied.append((phrase, cols))
                continue
            linked = [col for col in cols if _name_linked(measure, col)]
            if linked:
                applied.append((phrase, linked))
            elif len(measure_cols) == 1:
                applied.append((phrase, cols))
            else:
                usable = False
                break
        if usable and applied:
            pairings.append((measure, applied))
    return pairings


def _implicit_value_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
    numeric_cols: set[str],
    *,
    aliases: list[tuple[str, str]] | tuple[()] = (),
    group_col: str | None = None,
    info: dict[str, Any] | None = None,
) -> QAAnswer | None:
    """Handle requests that filter on category values without saying "where".

    Works from the values present in the data, whatever the dataset: counting
    rows ("how many orders from X?", "how many matches did X play?"), aggregating
    a measure ("total goals for X", "average price in X"), target rates
    ("churn rate for X"), and row listings ("show X orders").
    """
    ql = question.lower()
    if (
        group_col is not None
        or _GROUP_MARK_RE.search(ql)
        or _CHART_WORDS_RE.search(ql)
        or re.search(r"\b(predict|predicts?|prediction|forecast|simulate|what\s+if)\b", ql)
    ):
        return None
    count_phrase = _COUNT_PHRASE_RE.search(ql) is not None
    measure_cols = [] if count_phrase else _measure_columns(question, numeric_cols, variants, aliases)
    # Strip full column names only: a short alias ("month" for tenure_months) must
    # not erase a category value that happens to contain the same word.
    target_col_name = info["name"] if info is not None else None
    matches = _value_matches(question, data, profile, variants, set(numeric_cols))
    matches = _reduce_target_value_matches(matches, target_col_name, question)
    matches = _restrict_matches_by_column_scope(question, matches, data)
    if not matches:
        return None
    agg = _detect_agg(ql)
    rate_intent = _m(ql, _RATE_WORDS)
    count_intent = _m(ql, r"\b(how many|how much|count|number of)\b") or count_phrase
    listing_intent = agg is None and _m(ql, _LISTING_WORDS)
    target_name = info["name"] if info is not None else None
    if (
        not measure_cols
        and not count_intent
        and not rate_intent
        and agg in _STAT_AGGS
        and info is not None
        and info.get("task") == "regression"
        and target_name in data.columns
    ):
        measure_cols = [target_name]  # "average for X" -> average of the regression target
    if (
        agg is None
        and not count_intent
        and not listing_intent
        and not rate_intent
        and len(measure_cols) == 1
        and not _m(ql, r"^\s*(which|who|find|list|show|display|top|bottom|rank|give)\b")
    ):
        agg = "mean"  # "price for X" / "what is the price for X?"
    if agg is None and count_intent and measure_cols:
        agg = "sum"

    if not measure_cols and rate_intent and info is not None and target_name in data.columns:
        # A value that belongs to the target column names the class of interest
        # ("what share of X are <class>?"); other values are filters. With no
        # filter values this is the overall share of that class ("draw percentage").
        class_phrase: str | None = None
        filter_matches: list[tuple[str, list[str]]] = []
        for phrase, cols in matches:
            non_target = [col for col in cols if col != target_name]
            if non_target:
                filter_matches.append((phrase, non_target))
            elif class_phrase is None:
                class_phrase = phrase
        if not filter_matches and class_phrase is None:
            return None
        if filter_matches:
            mask, cond_text = _value_condition_mask(data, filter_matches)
            if mask is None:
                return None
        else:
            mask = pd.Series(True, index=data.index)
            cond_text = ""
        classes = [
            str(c) for c in (
                info.get("classes") or sorted(data[target_name].dropna().astype(str).unique().tolist())
            )
        ]
        series = data.loc[mask, target_name].dropna().astype(str)
        matched = int(mask.sum())
        total = len(data)
        if class_phrase is not None:
            wanted = _actual_category_value(data, target_name, class_phrase)
            positive: str | None = next(
                (c for c in classes if c.strip().lower() == str(wanted).strip().lower()), None
            )
        else:
            positive = classes[-1] if len(classes) == 2 else None
        note = f"Filter applied: {cond_text}." if cond_text else ""
        if positive is not None:
            hit = int((series == positive).sum())
            valid = int(len(series))
            rate = round(100.0 * hit / valid, 1) if valid else 0.0
            if cond_text:
                text = (
                    f"Among the **{matched:,}** matching rows (out of {total:,}), **{rate}%** have "
                    f"`{target_name}` = `{positive}` ({hit:,} of {valid:,} rows)."
                )
            else:
                text = (
                    f"Across the **{valid:,}** rows with a recorded `{target_name}` value, "
                    f"**{rate}%** have `{target_name}` = `{positive}` ({hit:,} of {valid:,} rows)."
                )
            table_frame = pd.DataFrame(
                {
                    "metric": [f"{positive} rows", "rate (%)", "matching rows"],
                    "value": [f"{hit:,}", f"{rate:.1f}%", f"{matched:,}"],
                }
            )
        elif len(classes) > 2:
            counts = series.value_counts()
            valid = int(len(series)) or 1
            table_frame = pd.DataFrame(
                {
                    target_name: counts.index.astype(str),
                    "rows": counts.values.astype(int),
                    "share (%)": (100.0 * counts.values / valid).round(1),
                }
            )
            text = (
                f"Among the **{matched:,}** matching rows (out of {total:,}), the `{target_name}` "
                "breakdown is in the table."
            )
        else:
            return None
        return QAAnswer(
            question=question,
            answer=text,
            kind="filter",
            table=_records(table_frame),
            rows_matched=matched if filter_matches else valid,
            note=note or None,
        )

    if measure_cols and agg in _STAT_AGGS:
        pairings = _pair_measure_columns(measure_cols, matches)
        if not pairings:
            return None
        combined_mask: pd.Series | None = None
        descs: list[str] = []
        pieces: list[pd.Series] = []
        used: list[str] = []
        for measure, applied in pairings:
            mask, desc = _value_condition_mask(data, applied)
            if mask is None:
                continue
            pieces.append(pd.to_numeric(data.loc[mask, measure], errors="coerce").dropna())
            if measure not in used:
                used.append(measure)
            if desc not in descs:
                descs.append(desc)
            combined_mask = mask if combined_mask is None else (combined_mask | mask)
        if not pieces or combined_mask is None or not descs:
            return None
        values = pd.concat(pieces) if len(pieces) > 1 else pieces[0]
        measure_text = " + ".join(f"`{name}`" for name in used)
        if len(descs) == 1:
            cond_text = descs[0]
        else:
            cond_text = " or ".join(
                f"({desc})" if " and " in desc else desc for desc in descs
            )
        matched = int(combined_mask.sum())
        total = len(data)
        note = f"Filter applied: {cond_text}."
        if matched > 10:
            note += " Table shows the first 10 matching rows."
        if values.empty:
            return QAAnswer(
                question=question,
                answer=f"No numeric {measure_text} values are recorded for rows where {cond_text}.",
                kind="filter",
                rows_matched=matched,
                note=note,
            )
        stat = float(getattr(values, agg)())
        text = (
            f"{_AGG_LABELS[agg]} of {measure_text} where {cond_text}: **{_num(stat)}** "
            f"({len(values):,} non-missing value(s) across {matched:,} matching row(s), "
            f"out of {total:,} total)."
        )
        shown = data.loc[combined_mask].head(10)
        return QAAnswer(
            question=question,
            answer=text,
            kind="filter",
            table=_records(shown) if matched else None,
            rows_matched=matched,
            note=note,
        )

    if not measure_cols and count_intent and not rate_intent:
        combined_mask, cond_text = _value_condition_mask(data, matches)
        if combined_mask is None:
            return None
        matched = int(combined_mask.sum())
        total = len(data)
        share = 100.0 * matched / total if total else 0.0
        note = f"Filter applied: {cond_text}."
        if matched > 10:
            note += " Table shows the first 10 matching rows."
        return QAAnswer(
            question=question,
            answer=f"**{matched:,}** of {total:,} rows ({share:.1f}%) match {cond_text}.",
            kind="filter",
            table=_records(data.loc[combined_mask].head(10)) if matched else None,
            rows_matched=matched,
            note=note,
        )

    listing_verb = _m(ql, r"\b(show|list|display|find|filter|see|give me)\b")
    if (
        not count_intent
        and not rate_intent
        and agg is None
        and (listing_verb or (not measure_cols and listing_intent))
    ):
        combined_mask, cond_text = _value_condition_mask(data, matches)
        if combined_mask is None:
            return None
        matched = int(combined_mask.sum())
        if matched == 0:
            return QAAnswer(
                question=question,
                answer=f"No rows match {cond_text}.",
                kind="list",
                rows_matched=0,
            )
        shown = data.loc[combined_mask].head(20)
        note = f"Filter applied: {cond_text}."
        if matched > len(shown):
            note += f" Showing the first {len(shown)} matching rows."
        return QAAnswer(
            question=question,
            answer=f"Showing {len(shown):,} of {matched:,} rows where {cond_text}.",
            kind="list",
            table=_records(shown),
            rows_matched=matched,
            note=note,
        )

    return None


# ---------------------------------------------------------------------------
# Target information
# ---------------------------------------------------------------------------

def _target_info(
    data: pd.DataFrame, profile: DatasetProfile, modeling: ModelingResult | None, target: str | None
) -> dict[str, Any] | None:
    if not target or target not in data.columns:
        return None
    column = profile.column(target)
    if column is None or column.role not in ("categorical", "numeric"):
        return None
    if modeling is not None and modeling.target == target:
        return {
            "name": target,
            "task": modeling.task_type,
            "classes": modeling.classes,
            "summary": modeling.target_summary,
        }
    if column.role == "categorical":
        series = data[target].dropna().astype(str)
        classes = sorted(series.unique().tolist())
        if not 2 <= len(classes) <= 50:
            return None
        counts = series.value_counts()
        total = int(counts.sum()) or 1
        summary = {
            "classes": classes,
            "counts": {cls: int(counts.get(cls, 0)) for cls in classes},
            "percentages": {cls: round(100.0 * int(counts.get(cls, 0)) / total, 1) for cls in classes},
        }
        return {"name": target, "task": "classification", "classes": classes, "summary": summary}
    numeric = pd.to_numeric(data[target], errors="coerce").dropna()
    summary = {
        "mean": float(numeric.mean()) if len(numeric) else None,
        "median": float(numeric.median()) if len(numeric) else None,
        "min": float(numeric.min()) if len(numeric) else None,
        "max": float(numeric.max()) if len(numeric) else None,
    }
    return {"name": target, "task": "regression", "classes": None, "summary": summary}


# ---------------------------------------------------------------------------
# Rule handlers (each returns a QAAnswer)
# ---------------------------------------------------------------------------

def _quality_answer(question: str, profile: DatasetProfile) -> QAAnswer:
    n, m = profile.n_rows, profile.n_columns
    total_cells = max(1, n * m)
    missing_cells = sum(c.missing_count for c in profile.columns)
    lines = [
        "**Data quality check**",
        f"- Overall missing cells: **{100.0 * missing_cells / total_cells:.1f}%** "
        f"({missing_cells:,} of {total_cells:,})",
    ]
    missing_cols = sorted(
        (c for c in profile.columns if c.missing_count > 0), key=lambda c: c.missing_pct, reverse=True
    )
    if missing_cols:
        lines.append("- Columns with missing values:")
        for col in missing_cols[:10]:
            lines.append(f"  - `{col.name}`: {col.missing_count:,} missing ({col.missing_pct:.1f}%)")
    else:
        lines.append("- No missing values were found in any column.")
    lines.append(f"- Duplicate rows: **{profile.duplicate_rows:,}**")
    constant = [
        c.name for c in profile.columns if c.unique_count <= 1 and c.missing_pct < 100.0
    ]
    if constant:
        lines.append("- Single-value (constant) columns: " + ", ".join(f"`{c}`" for c in constant))
    other = [
        w for w in profile.warnings
        if "missing values" not in w.lower() and "duplicate" not in w.lower()
        and "completely empty" not in w.lower() and "single value" not in w.lower()
    ]
    if other:
        lines.append("- Other notes:")
        lines.extend(f"  - {w}" for w in other[:6])
    return QAAnswer(question=question, answer="\n".join(lines), kind="quality")


def _schema_answer(question: str, profile: DatasetProfile) -> QAAnswer:
    rows = [
        {
            "Column": c.name,
            "Role": c.role,
            "Missing (%)": c.missing_pct,
            "Unique values": c.unique_count,
        }
        for c in profile.columns
    ]
    listing = ", ".join(f"`{c.name}` ({c.role})" for c in profile.columns)
    text = f"The dataset has **{profile.n_rows:,}** rows and **{profile.n_columns}** columns: {listing}."
    return QAAnswer(question=question, answer=text, kind="schema", table=rows)


def _distribution_answer(question: str, data: pd.DataFrame, info: dict[str, Any]) -> QAAnswer:
    target = info["name"]
    series = data[target].dropna()
    if info["task"] == "classification":
        counts = series.astype(str).value_counts()
        total = int(counts.sum()) or 1
        table = pd.DataFrame(
            {
                "class": counts.index.astype(str),
                "rows": counts.values.astype(int),
                "share (%)": (100.0 * counts.values / total).round(1),
            }
        )
        parts = ", ".join(
            f"`{cls}` {count:,} ({100.0 * count / total:.1f}%)" for cls, count in counts.items()
        )
        text = (
            f"`{target}` has **{len(counts)}** classes across {total:,} non-missing rows: {parts}."
        )
        return QAAnswer(
            question=question, answer=text, kind="target", table=_records(table), rows_matched=total
        )
    values = pd.to_numeric(series, errors="coerce").dropna()
    text = (
        f"`{target}` is numeric: mean {_num(values.mean())}, median {_num(values.median())}, "
        f"min {_num(values.min())}, max {_num(values.max())} ({len(values):,} rows)."
    )
    return QAAnswer(question=question, answer=text, kind="target", rows_matched=len(values))


def _filtered_target_distribution_answer(
    question: str,
    data: pd.DataFrame,
    info: dict[str, Any],
    filter_matches: list[tuple[str, list[str]]],
) -> QAAnswer | None:
    """Target class distribution inside rows selected by implicit category filters."""
    mask, cond_text = _value_condition_mask(data, filter_matches)
    if mask is None:
        return None
    target = info["name"]
    matched = int(mask.sum())
    series = data.loc[mask, target].dropna().astype(str)
    total = len(data)
    if series.empty:
        return QAAnswer(
            question=question,
            answer=f"No rows with a recorded `{target}` value where {cond_text} (out of {total:,} rows).",
            kind="filter",
            rows_matched=0,
            note=f"Filter applied: {cond_text}.",
        )
    counts = series.value_counts()
    valid = int(counts.sum()) or 1
    table = pd.DataFrame(
        {
            "class": counts.index.astype(str),
            "rows": counts.values.astype(int),
            "share (%)": (100.0 * counts.values / valid).round(1),
        }
    )
    parts = ", ".join(
        f"`{cls}` {count:,} ({100.0 * count / valid:.1f}%)" for cls, count in counts.items()
    )
    text = (
        f"Among the **{matched:,}** rows where {cond_text} (out of {total:,}), `{target}` has "
        f"**{len(counts)}** classes across {valid:,} non-missing rows: {parts}."
    )
    return QAAnswer(
        question=question,
        answer=text,
        kind="filter",
        table=_records(table),
        rows_matched=matched,
        note=f"Filter applied: {cond_text}.",
    )


def _drivers_answer(question: str, modeling: ModelingResult | None) -> QAAnswer:
    if modeling is None or modeling.best() is None:
        text = (
            "No model has been trained for this run, so there is no feature-importance analysis yet. "
            "Pick a prediction target in the sidebar and press **Analyze dataset**, then ask again."
        )
        return QAAnswer(question=question, answer=text, kind=_HELP_KIND)
    best = modeling.best()
    assert best is not None
    if not best.importances:
        text = (
            f"The best model ({best.name}) did not expose feature importances, "
            f"so I can't rank the drivers of `{modeling.target}`."
        )
        return QAAnswer(question=question, answer=text, kind="drivers")
    lines = [
        f"For predicting `{modeling.target}` ({modeling.task_type}), the best model is "
        f"**{best.name}** ({modeling.metric_label} {_fmt_score(best.cv_mean)} in cross-validation, "
        f"{_fmt_score(best.test_metrics.get(modeling.metric))} on the hold-out test set).",
        "",
        "Most influential features (share of the model's explanatory weight):",
    ]
    for rank, item in enumerate(best.importances[:6], start=1):
        lines.append(f"{rank}. `{item['feature']}` — {float(item['importance']):.1f}%")
    lines.append("")
    lines.append("Importance shows association, not proof of cause and effect.")
    return QAAnswer(question=question, answer="\n".join(lines), kind="drivers", table=best.importances[:10])


def _filter_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    conditions: list[Condition],
    main: str,
    info: dict[str, Any] | None,
    variants: list[tuple[str, str]],
    aliases: list[tuple[str, str]] | tuple[()] = (),
) -> QAAnswer | None:
    mask = _apply_conditions(data, conditions)
    if mask is None:
        return None
    total = len(data)
    subset = data.loc[mask]
    matched = int(len(subset))
    cond_text = _describe_conditions(conditions)
    note = f"Filter applied: {cond_text}."
    if matched == 0:
        return QAAnswer(
            question=question,
            answer=f"No rows match {cond_text} (out of {total:,} rows).",
            kind="filter",
            rows_matched=0,
            note=note,
        )

    ql = question.lower()
    main_l = main.lower()
    agg = _detect_agg(main_l)
    rate_intent = _m(ql, _RATE_WORDS)
    count_intent = _m(ql, r"\b(how many|count|number of)\b")
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & set(map(str, data.columns))
    # Full column names win over shorter measure aliases ("goals" -> homeGoals/awayGoals).
    base_hits = _find_columns_in_order(main_l, variants, allowed=numeric_cols)
    alias_hits = (
        _find_columns_in_order(main_l, list(aliases), allowed=numeric_cols) if not base_hits else []
    )
    measured = base_hits or alias_hits
    # "how many homeGoals where ..." / "how many goals where ..." sums the named
    # numeric measure(s) instead of counting rows.
    if agg is None and count_intent and not rate_intent and measured:
        agg = "sum"
    stat_cols = measured if agg in _STAT_AGGS else []
    if agg in _STAT_AGGS and agg != "sum":
        stat_cols = stat_cols[:1]

    target_task = info["task"] if info else None
    positive = str(info["classes"][-1]) if info and info["task"] == "classification" and info["classes"] else None

    # Natural defaults when the question names the target but no operation:
    # "price where location = X" -> average price; "churn where contract = X" -> churn rate.
    if agg is None and not rate_intent and info is not None:
        target_mentioned = (
            _find_column(main_l, list(variants) + list(aliases), allowed={info["name"]}) is not None
        )
        if target_mentioned and target_task == "regression":
            agg = "mean"
        elif target_mentioned and target_task == "classification":
            rate_intent = True

    lines: list[str] = []
    table_frame: pd.DataFrame | None = None
    is_preview = False

    if agg in _STAT_AGGS and stat_cols and not (target_task == "classification" and rate_intent):
        if len(stat_cols) == 1:
            values = pd.to_numeric(subset[stat_cols[0]], errors="coerce").dropna()
        else:
            values = pd.concat(
                [pd.to_numeric(subset[col], errors="coerce").dropna() for col in stat_cols]
            )
        label = " + ".join(f"`{col}`" for col in stat_cols)
        if len(values) == 0:
            lines.append(f"{label} has no numeric values in the matching rows.")
        else:
            stat = float(getattr(values, agg)())
            lines.append(
                f"{_AGG_LABELS[agg]} {label} for the **{matched:,}** matching rows "
                f"(out of {total:,}): **{_num(stat)}** — from {len(values):,} non-missing values."
            )
    elif target_task == "classification" and info is not None and positive is not None and (
        rate_intent or agg in _STAT_AGGS
    ):
        series = subset[info["name"]].dropna().astype(str)
        classes = [str(c) for c in (info["classes"] or [])]
        if len(classes) == 2:
            hit = int((series == positive).sum())
            valid = int(len(series))
            rate = round(100.0 * hit / valid, 1) if valid else 0.0
            lines.append(
                f"Among the **{matched:,}** matching rows (out of {total:,}), **{rate}%** have "
                f"`{info['name']}` = `{positive}` ({hit:,} of {valid:,} rows)."
            )
            table_frame = pd.DataFrame(
                {
                    "metric": [f"{positive} rows", "rate (%)", "matching rows"],
                    "value": [f"{hit:,}", f"{rate:.1f}%", f"{matched:,}"],
                }
            )
        else:
            counts = series.value_counts()
            valid = int(len(series)) or 1
            table_frame = pd.DataFrame(
                {
                    info["name"]: counts.index.astype(str),
                    "rows": counts.values.astype(int),
                    "share (%)": (100.0 * counts.values / valid).round(1),
                }
            )
            lines.append(
                f"Among the **{matched:,}** matching rows (out of {total:,}), the `{info['name']}` "
                "breakdown is in the table."
            )
    elif target_task == "regression" and info is not None and agg in _STAT_AGGS:
        values = pd.to_numeric(subset[info["name"]], errors="coerce").dropna()
        if len(values):
            stat = float(getattr(values, agg)())
            lines.append(
                f"{_AGG_LABELS[agg]} `{info['name']}` for the **{matched:,}** matching rows "
                f"(out of {total:,}): **{_num(stat)}** — from {len(values):,} non-missing values."
            )
    elif stat_cols and agg in _STAT_AGGS:
        values = pd.concat([pd.to_numeric(subset[col], errors="coerce").dropna() for col in stat_cols])
        label = " + ".join(f"`{col}`" for col in stat_cols)
        if len(values):
            stat = float(getattr(values, agg)())
            lines.append(
                f"{_AGG_LABELS[agg]} {label} for the **{matched:,}** matching rows "
                f"(out of {total:,}): **{_num(stat)}**."
            )

    if not lines:
        share = 100.0 * matched / total if total else 0.0
        lines.append(f"**{matched:,}** of {total:,} rows ({share:.1f}%) match {cond_text}.")

    if table_frame is None:
        table_frame = pd.DataFrame(_records(subset.head(10)))
        is_preview = True
    else:
        table_frame = table_frame.copy()
        for col in table_frame.columns:
            if pd.api.types.is_float_dtype(table_frame[col]):
                table_frame[col] = table_frame[col].round(2)

    return QAAnswer(
        question=question,
        answer="\n".join(lines),
        kind="filter",
        table=_records(table_frame) if table_frame is not None and len(table_frame) else None,
        rows_matched=matched,
        note=note + (" Table shows the first 10 matching rows." if is_preview and matched > 10 else ""),
    )


def _detect_group_column(
    question: str,
    variants: list[tuple[str, str]],
    profile: DatasetProfile,
    info: dict[str, Any] | None,
    data_columns: set[str],
) -> str | None:
    target_cat = info["name"] if info and info["task"] == "classification" else None
    categorical = {
        c.name for c in profile.columns
        if c.role == "categorical" and c.name in data_columns
    }
    numeric = {c.name for c in profile.columns if c.role == "numeric" and c.name in data_columns}
    allowed = categorical | ({target_cat} if target_cat else set())
    target_group_hits: list[str] = []
    for match in _GROUP_MARK_RE.finditer(question):
        after = question[match.end():]
        col_after = _find_column(after, variants)
        if col_after is not None and col_after != target_cat and col_after in allowed:
            return col_after
        if col_after is not None and col_after in numeric:
            # e.g. "top 5 locations by average price": the group column sits before "by".
            col_before = _find_column(question[: match.start()], variants, allowed=allowed)
            if col_before is not None and col_before != col_after:
                return col_before
        if col_after is not None and col_after == target_cat:
            # e.g. "top 5 contract_type by churn rate": group before "by", target after it.
            col_before = _find_column(
                question[: match.start()], variants, allowed=allowed - {target_cat}
            )
            if col_before is not None:
                return col_before
            target_group_hits.append(col_after)
    if target_group_hits:
        return target_group_hits[0]

    # Chart/count phrasing without "by": "pie chart of modelPick", "bar chart of region".
    # The target column is left to the overall/filtered target-distribution handlers.
    non_target_categorical = categorical - ({target_cat} if target_cat else set())
    for match in re.finditer(
        r"\b(?:distribution|breakdown|share|proportion|counts?|frequency|pie(?:\s+chart)?|"
        r"bar(?:\s+chart)?|chart|plot)\s+(?:of|for|showing|show)\s+(.+)",
        question,
        flags=re.I,
    ):
        col = _find_column(question[match.start(1):], variants, allowed=non_target_categorical)
        if col is not None:
            return col

    # No "by/per/..." marker: questions like "which location has the highest average price?"
    # or "which species has the highest average petal length?" still ask for a grouped
    # comparison. "What is/are ...?" and "what percentage ...?" are statistics/distribution
    # questions, not "which <group> ..." comparisons.
    for match in re.finditer(
        r"\b(?:which|what)\s+(?!(?:is|are|was|were|does|do|did|has|have|the|a|an|percentage|share|proportion|number|fraction)\b)",
        question,
        flags=re.I,
    ):
        col = _find_column(question[match.end():], variants, allowed=allowed)
        if col is not None:
            return col
    return None


def _grouped_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    group_col: str,
    info: dict[str, Any] | None,
    variants: list[tuple[str, str]],
) -> QAAnswer | None:
    ql = question.lower()
    sub = data.loc[data[group_col].notna()].copy()
    if sub.empty:
        return QAAnswer(
            question=question,
            answer=f"`{group_col}` has no non-missing values to group by.",
            kind="group",
        )
    rows_count = sub.groupby(group_col).size().rename("rows")
    total_groups = int(len(rows_count))
    agg = _detect_agg(ql)
    rate_intent = _m(ql, _RATE_WORDS) or _m(ql, r"\baccuracy\b")
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & set(map(str, data.columns))
    categorical_cols = {c.name for c in profile.columns if c.role == "categorical"}
    target_name = info["name"] if info else None
    target_is_categorical = info is not None and info["task"] == "classification" and target_name != group_col
    target_is_numeric = info is not None and info["task"] == "regression" and target_name != group_col

    # Boolean-flag rates by group: "accuracy by league", "pass rate by region".
    flag_res = _resolve_flag(question, data, profile, variants, target_name=target_name)
    if (
        flag_res is not None
        and flag_res[0] != group_col
        and flag_res[0] != target_name
        and (rate_intent or agg is None)
    ):
        flag_col, truthy, falsy, negative = flag_res
        desired_key = falsy if negative else truthy
        flag_sub = sub.loc[sub[flag_col].notna()].copy()
        if flag_sub.empty:
            return QAAnswer(
                question=question,
                answer=f"`{flag_col}` has no non-missing values to group by `{group_col}`.",
                kind="group",
            )
        flags_series = flag_sub[flag_col].astype(str).str.strip().str.lower()
        flag_sub["__hit"] = (flags_series == desired_key).astype(int)
        grouped = flag_sub.groupby(group_col).agg(rows=("__hit", "size"), hits=("__hit", "sum"))
        grouped["hits"] = grouped["hits"].astype(int)
        grouped["rate_pct"] = (100.0 * grouped["hits"] / grouped["rows"]).round(1)
        actual_desired = next(
            (
                v for v in flag_sub[flag_col].dropna().astype(str).str.strip().unique()
                if v.lower() == desired_key
            ),
            desired_key,
        )
        hit_col = f"{flag_col} = {actual_desired}"
        grouped = grouped.rename(columns={"hits": hit_col, "rate_pct": "rate (%)"})
        asc, explicit = _sort_direction(ql, default_asc=False)
        direction = "lowest" if asc else "highest"
        n_requested = _requested_n(ql)
        shown = _sorted_head(grouped, "rate (%)", asc, n_requested)
        top_group = str(shown.index[0])
        top_row = shown.iloc[0]
        narrative = (
            f"`{flag_col}` = `{actual_desired}` rate by `{group_col}`. "
            f"{direction.capitalize()}: **{top_group}** with **{float(top_row['rate (%)']):.1f}%** "
            f"({int(top_row[hit_col]):,} of {int(top_row['rows']):,} rows)."
        )
        shown_print = shown.reset_index().rename(columns={shown.index.name or "index": group_col})
        for col in shown_print.columns:
            if pd.api.types.is_float_dtype(shown_print[col]):
                shown_print[col] = shown_print[col].round(2)
        return QAAnswer(
            question=question,
            answer=narrative,
            kind="group",
            table=_records(shown_print),
            rows_matched=int(shown["rows"].sum()),
            note=_group_note(len(shown), int(len(grouped)), n_requested),
        )

    mentioned_metrics = [
        col for col in _measure_columns(ql, numeric_cols, variants) if col != group_col
    ]
    metric_col = mentioned_metrics[0] if mentioned_metrics else None
    if metric_col is not None and agg is None:
        # "which league has the most homeGoals?" asks for a total, while a
        # bare "... highest homeGoals by league" defaults to the average.
        # "top 5 teams by goals" (no average wording) also means totals.
        if _m(ql, r"\b(top|bottom)\s+\d+\b") and not _m(
            ql, r"\b(average|avg|mean|median|rate|rates|percentage|percent|share|proportion|ratio)\b"
        ):
            agg = "sum"
        else:
            agg = "sum" if _m(ql, r"\bmost\b") and not _m(ql, r"\b(highest|top|average|avg|mean)\b") else "mean"
    row_count_intent = bool(
        _m(
            ql,
            r"\b(how many rows|number of rows|row counts?|count of rows|most rows|fewest rows|"
            r"rows? (?:in each|per|by|for each)|rows? for each)\b",
        )
    )
    if metric_col is None and not row_count_intent:
        if agg is not None and target_is_numeric:
            metric_col = target_name  # type: ignore[assignment]
        if target_is_numeric and agg is None and not rate_intent:
            metric_col = target_name  # type: ignore[assignment]
            agg = "mean"

    mentions_target = (
        target_name is not None and target_name in data.columns
        and _find_column(ql, variants, allowed={target_name}) is not None
    )
    asc, explicit = _sort_direction(ql, default_asc=False)
    direction = "lowest" if asc else "highest"
    n_requested = _requested_n(ql)
    table_note = ""

    result: pd.DataFrame
    sort_col: str
    narrative: str

    target_classes: list[str] = []
    if target_is_categorical and info is not None and target_name is not None and target_name in data.columns:
        target_classes = [
            str(c) for c in (info["classes"] or sorted(sub[target_name].dropna().astype(str).unique().tolist()))
        ]
    # "draw a pie chart showing share of matches by league" uses "draw" as a
    # chart verb, not the target class value "draw"; ignore chart-verb phrases.
    class_question = re.sub(
        r"\bdraw\s+(?:me\s+)?(?:(?:a|an|the)\s+)?(?:[\w-]+\s+)?"
        r"(?:chart|plot|graph|diagram|histogram|visuali[sz]ation|pie|bar|line|scatter|donut|doughnut)\b",
        " ",
        question,
        flags=re.I,
    )
    padded_q = _norm(class_question)
    class_mentioned = any(
        f" {phrase} " in padded_q
        for phrase in (_norm(cls).strip() for cls in target_classes)
        if len(phrase) >= 2 and phrase not in _IMPLICIT_STOP_VALUES
    )
    if (
        target_is_categorical
        and info is not None
        and target_name is not None
        and target_name in data.columns
        # The breakdown is about the target: either its name or one of its class
        # values is in the question ("churn rate by contract_type", "draw rate by
        # league"). "share of matches by league" has neither and counts rows.
        and (mentions_target or class_mentioned)
        and not (agg in _STAT_AGGS and metric_col is not None and not rate_intent)
    ):
        series = sub[target_name].astype(str)
        classes = target_classes or [str(c) for c in (info["classes"] or sorted(series.dropna().unique().tolist()))]
        result = rows_count.to_frame()
        if len(classes) == 2:
            positive = classes[-1]
            hit = (series == positive).groupby(sub[group_col]).sum()
            result[f"{positive} rows"] = hit.astype(int)
            result["rate_pct"] = (100.0 * hit / result["rows"]).round(1)
            sort_col = "rate_pct"
            result = result.rename(columns={"rate_pct": "rate (%)"})
            sort_col = "rate (%)"
            shown = _sorted_head(result, sort_col, asc, n_requested)
            top_group = str(shown.index[0])
            top_row = shown.iloc[0]
            narrative = (
                f"`{target_name}` rate by `{group_col}` — positive class `{positive}`. "
                f"{direction.capitalize()}: **{top_group}** with **{float(top_row['rate (%)']):.1f}%** "
                f"({int(top_row[f'{positive} rows']):,} of {int(top_row['rows']):,} rows)."
            )
            table_note = _group_note(len(shown), total_groups, n_requested)
        else:
            cross = pd.crosstab(sub[group_col], series, normalize="index") * 100.0
            cross = cross.reindex(columns=classes, fill_value=0.0).round(1)
            result = pd.concat([result, cross], axis=1)
            sort_col = "rows"
            shown = _sorted_head(result, sort_col, asc, n_requested)
            narrative = (
                f"`{target_name}` class distribution by `{group_col}` (row percentages per group). "
                f"Largest group: **{str(shown.index[0])}** with {int(shown.iloc[0]['rows']):,} rows."
            )
            table_note = _group_note(len(shown), total_groups, n_requested)
    elif metric_col is not None and agg in _STAT_AGGS:
        metric_cols = mentioned_metrics if len(mentioned_metrics) > 1 else [metric_col]
        label = " + ".join(metric_cols)
        if len(metric_cols) > 1 and agg in ("sum", "mean"):
            numeric_frame = sub[metric_cols].apply(pd.to_numeric, errors="coerce")
            values = numeric_frame.sum(axis=1, min_count=1)
        else:
            values = pd.to_numeric(sub[metric_col], errors="coerce")
        pairs = pd.DataFrame({"group": sub[group_col].values, "value": values.values}).dropna()
        if pairs.empty:
            return QAAnswer(
                question=question,
                answer=f"`{label}` has no numeric values to aggregate.",
                kind="group",
            )
        stats = pairs.groupby("group")["value"].agg(agg).rename(f"{agg} {label}")
        result = pd.concat([rows_count, stats], axis=1)
        sort_col = f"{agg} {label}"
        shown = _sorted_head(result, sort_col, asc, n_requested)
        top_group = str(shown.index[0])
        top_row = shown.iloc[0]
        narrative = (
            f"{_AGG_LABELS[agg]} `{label}` by `{group_col}`. "
            f"{direction.capitalize()}: **{top_group}** with **{_num(top_row[sort_col])}** "
            f"(from {int(top_row['rows']):,} rows)."
        )
        table_note = _group_note(len(shown), total_groups, n_requested)
    else:
        counts = rows_count.sort_values(ascending=asc if explicit else False, kind="mergesort")
        result = counts.to_frame()
        result["share (%)"] = (100.0 * result["rows"] / int(rows_count.sum())).round(1)
        sort_col = "rows"
        result = result.sort_values(sort_col, ascending=asc if explicit else False, kind="mergesort")
        shown = result.head(n_requested) if n_requested else result.head(15)
        top_group = str(shown.index[0])
        top_row = shown.iloc[0]
        superlative = "Least common" if (explicit and asc) else "Most common"
        narrative = (
            f"Rows by `{group_col}`. {superlative}: **{top_group}** with **{int(top_row['rows']):,}** rows "
            f"({float(top_row['share (%)']):.1f}%)."
        )
        table_note = _group_note(len(shown), total_groups, n_requested)

    shown_print = shown.reset_index().rename(columns={shown.index.name or "index": group_col})
    for col in shown_print.columns:
        if pd.api.types.is_float_dtype(shown_print[col]):
            shown_print[col] = shown_print[col].round(2)
    return QAAnswer(
        question=question,
        answer=narrative,
        kind="group",
        table=_records(shown_print),
        rows_matched=int(shown["rows"].sum()),
        note=table_note or None,
    )


def _sorted_head(result: pd.DataFrame, sort_col: str, asc: bool, n: int | None) -> pd.DataFrame:
    ordered = result.sort_values(sort_col, ascending=asc, kind="mergesort")
    return ordered.head(n) if n else ordered.head(15)


def _group_note(shown_count: int, total_groups: int, n_requested: int | None) -> str:
    if shown_count >= total_groups:
        return f"{total_groups} group{'s' if total_groups != 1 else ''} in total."
    if n_requested is not None:
        return f"Showing the requested top {shown_count} of {total_groups} groups."
    return f"Showing {shown_count} of {total_groups} groups."


def _stat_answer(question: str, data: pd.DataFrame, col: str, agg: str) -> QAAnswer:
    values = pd.to_numeric(data[col], errors="coerce").dropna()
    if values.empty:
        return QAAnswer(question=question, answer=f"`{col}` has no numeric values.", kind="stat")
    stat = float(getattr(values, agg)())
    text = (
        f"{_AGG_LABELS[agg]} `{col}` across all {len(values):,} non-missing rows is **{_num(stat)}** "
        f"(min {_num(values.min())}, max {_num(values.max())})."
    )
    return QAAnswer(question=question, answer=text, kind="stat", rows_matched=len(values))


def _combined_measure_answer(
    question: str, data: pd.DataFrame, measures: list[str], agg: str
) -> QAAnswer | None:
    """Statistic of several numeric columns added together row by row."""
    cols = [col for col in measures if col in data.columns]
    if len(cols) < 2:
        return None
    frame = pd.DataFrame({col: pd.to_numeric(data[col], errors="coerce") for col in cols})
    values = frame.sum(axis=1, min_count=1).dropna()
    if values.empty:
        return None
    stat = float(getattr(values, agg)())
    label = " + ".join(f"`{col}`" for col in cols)
    if agg == "sum":
        text = (
            f"Total of {label} across all {len(values):,} rows with a value is **{_num(stat)}** "
            f"(min {_num(values.min())}, max {_num(values.max())})."
        )
    else:
        text = (
            f"{_AGG_LABELS[agg]} of {label} per row across {len(values):,} rows with a value is "
            f"**{_num(stat)}** (min {_num(values.min())}, max {_num(values.max())})."
        )
    return QAAnswer(question=question, answer=text, kind="stat", rows_matched=len(values))


def _boolean_flag_answer(question: str, data: pd.DataFrame, col: str, ql: str) -> QAAnswer | None:
    """Answer "how many orders were shipped?" for a Yes/No or True/False column."""
    if _m(ql, r"\b(unique|distinct|different|missing|null|empty)\b"):
        return None
    values = data[col].dropna().astype(str).str.strip()
    lowered = {value.lower(): value for value in values.unique()}
    if len(lowered) != 2:
        return None
    truthy_key = next((key for key in ("yes", "true", "1") if key in lowered), None)
    falsy_key = next((key for key in ("no", "false", "0") if key in lowered), None)
    if truthy_key is None or falsy_key is None:
        return None
    hit = int((values.str.lower() == truthy_key).sum())
    valid = int(len(values))
    share = 100.0 * hit / valid if valid else 0.0
    return QAAnswer(
        question=question,
        answer=(
            f"**{hit:,}** of {valid:,} rows ({share:.1f}%) have `{col}` = `{lowered[truthy_key]}` "
            f"({valid - hit:,} have `{lowered[falsy_key]}`)."
        ),
        kind="overview",
        rows_matched=hit,
    )


def _flag_truthy_map(data: pd.DataFrame, profile: DatasetProfile) -> dict[str, tuple[str, str]]:
    """Categorical Yes/No, True/False or 1/0 columns mapped to (truthy, falsy)."""
    flags: dict[str, tuple[str, str]] = {}
    for col_profile in profile.columns:
        name = col_profile.name
        if name not in data.columns or col_profile.role in ("numeric", "datetime", "text", "id"):
            continue
        values = data[name].dropna().astype(str).str.strip()
        lowered = {value.lower() for value in values.unique()}
        if lowered == {"yes", "no"}:
            flags[name] = ("yes", "no")
        elif lowered == {"true", "false"}:
            flags[name] = ("true", "false")
        elif lowered == {"1", "0"}:
            flags[name] = ("1", "0")
    return flags


def _resolve_flag(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
    target_name: str | None = None,
) -> tuple[str, str, str, bool] | None:
    """Find the boolean flag column a rate/accuracy/listing question refers to.

    Returns (column, truthy, falsy, negative_intent). A named flag column/alias
    wins; otherwise words like "accuracy"/"correct"/"passed" pick a boolean
    column when the dataset has one, so "modelPick accuracy" can use a separate
    ``correct`` column without hard-coding either name.
    """
    flags = _flag_truthy_map(data, profile)
    if target_name is not None:
        flags.pop(target_name, None)
    if not flags:
        return None
    ql = question.lower()
    hits = _find_columns_in_order(question, variants, allowed=set(flags))
    hit = hits[0] if hits else None
    term_hit = _m(ql, _FLAG_WORDS)
    if hit is None and not term_hit:
        return None
    if hit is None:
        qwords = {_stem(word) for word in re.findall(r"[a-z0-9]+", ql) if len(word) >= 3}
        named = [col for col in flags if _name_words(col) & qwords]
        if named:
            hit = named[0]
        else:
            # "accuracy"/"correct"/"passed" can describe a flag column under a
            # different name, but only when the column name itself reads like an
            # outcome indicator ("correct", "passed", "is_valid"...). An unrelated
            # Yes/No column (e.g. "is_senior") must not stand in for accuracy.
            indicators = {_stem(word) for word in _FLAG_INDICATOR_WORDS}
            indicator_cols = [col for col in flags if _name_words(col) & indicators]
            if indicator_cols:
                hit = indicator_cols[0]
            else:
                # Explicit yes/no/true/false wording: use the matching boolean column.
                verbal = [
                    col
                    for col in flags
                    if re.search(rf"\b{re.escape(flags[col][0])}\b", ql)
                ]
                if verbal:
                    hit = verbal[0]
                else:
                    return None
    truthy, falsy = flags[hit]
    neg_hit = _m(ql, _FLAG_NEGATIVE_WORDS)
    explicit_not = _m(ql, r"\b(?:not|isn't|aren't|wasn't|weren't)\s+(?:correct|accurate|true|passed?)\b")
    positive_hit = _m(ql, _FLAG_POSITIVE_WORDS)
    negative = neg_hit and (not positive_hit or explicit_not)
    return hit, truthy, falsy, negative


def _flag_metric_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
    group_col: str | None,
    info: dict[str, Any] | None,
) -> QAAnswer | None:
    """Answer share/count/listing questions about Yes/No or True/False columns."""
    if group_col is not None:
        return None
    target_name = info["name"] if info is not None else None
    resolved = _resolve_flag(question, data, profile, variants, target_name=target_name)
    if resolved is None:
        return None
    col, truthy, falsy, negative = resolved
    ql = question.lower()
    if _m(ql, r"\b(unique|distinct|different|missing|null|empty)\b"):
        return None
    # Advice questions ("how do I improve accuracy?") are not dataset lookups.
    if _m(
        ql,
        r"\bhow (?:do|can|could|should|would|might|to)\b.*\b(get|improve|increase|boost|raise|"
        r"achieve|make|reduce|lower|fix|handle|deal|become|keep)\b",
    ):
        return None
    rate_intent = _m(ql, _RATE_WORDS) or _m(ql, r"\baccuracy\b")
    count_intent = _m(ql, r"\b(how many|how much|count|number of)\b")
    listing_intent = (
        _m(ql, r"\b(show|list|display|find|see|give me)\b") and not rate_intent and not count_intent
    )
    if not (rate_intent or count_intent or listing_intent):
        return None
    # Positive counts already go through the long-standing boolean-flag count path.
    direct = _find_columns_in_order(question, variants, allowed={col})
    if count_intent and not rate_intent and not negative and direct:
        return None

    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & set(map(str, data.columns))
    matches = _reduce_target_value_matches(
        _value_matches(question, data, profile, variants, numeric_cols), target_name, question
    )
    filter_matches: list[tuple[str, list[str]]] = []
    for phrase, cols in matches:
        non_flag = [c for c in cols if c != col]
        if non_flag:
            filter_matches.append((phrase, non_flag))
    mask: pd.Series | None = None
    cond_text = ""
    if filter_matches:
        mask, cond_text = _value_condition_mask(data, filter_matches)
        if mask is None:
            return None
    valid_mask = data[col].notna()
    if mask is not None:
        valid_mask &= mask
    subset = data.loc[valid_mask]
    if subset.empty:
        return QAAnswer(
            question=question,
            answer=f"No rows with a recorded `{col}` value match {cond_text or 'the question'}.",
            kind="filter",
            rows_matched=0,
        )
    desired_key = falsy if negative else truthy
    series_lower = subset[col].astype(str).str.strip().str.lower()
    hit_mask = series_lower == desired_key
    valid = int(len(subset))
    hits = int(hit_mask.sum())
    rate = round(100.0 * hits / valid, 1) if valid else 0.0
    actual_desired = next(
        (v for v in subset[col].dropna().astype(str).str.strip().unique() if v.lower() == desired_key),
        desired_key,
    )
    matched_rows = int(mask.sum()) if mask is not None else len(data)
    note = f"Filter applied: {cond_text}." if cond_text else ""
    if rate_intent:
        if cond_text:
            text = (
                f"Among the **{matched_rows:,}** rows matching {cond_text} ({valid:,} with a recorded "
                f"`{col}` value), **{rate}%** have `{col}` = `{actual_desired}` ({hits:,} of {valid:,} rows)."
            )
            if "accuracy" in ql and col.lower() not in ql:
                text += f"\nUsing `{col}` as the accuracy indicator."
        else:
            text = (
                f"Across the **{valid:,}** rows with a recorded `{col}` value, **{rate}%** have "
                f"`{col}` = `{actual_desired}` ({hits:,} of {valid:,} rows)."
            )
            if "accuracy" in ql and col.lower() not in ql:
                text += f"\nUsing `{col}` as the accuracy indicator."
        table = pd.DataFrame(
            {
                "metric": [f"{col} = {actual_desired} rows", "share (%)", "rows with a recorded value"],
                "value": [f"{hits:,}", f"{rate:.1f}%", f"{valid:,}"],
            }
        )
        return QAAnswer(
            question=question,
            answer=text,
            kind="stat",
            table=_records(table),
            rows_matched=matched_rows if cond_text else valid,
            note=note or None,
        )
    if listing_intent:
        shown = subset.loc[hit_mask].head(20)
        left = f" where {cond_text}" if cond_text else ""
        note_list = (note + " " if note else "") + f"Filter applied: `{col}` = `{actual_desired}`."
        if hits > len(shown):
            note_list += f" Showing the first {len(shown)} matching rows."
        return QAAnswer(
            question=question,
            answer=f"Showing {len(shown):,} of {hits:,} rows{left} with `{col}` = `{actual_desired}`.",
            kind="list",
            table=_records(shown),
            rows_matched=hits,
            note=note_list,
        )
    # Count with negative or indirect wording ("how many predictions were wrong?").
    text = (
        f"**{hits:,}** of {valid:,} rows with a recorded `{col}` value ({rate}%) have "
        f"`{col}` = `{actual_desired}`."
    )
    if cond_text:
        text += f" ({matched_rows:,} rows match {cond_text} in total.)"
    return QAAnswer(question=question, answer=text, kind="overview", rows_matched=hits, note=note or None)


def _counts_answer(question: str, data: pd.DataFrame, col: str, least: bool = False) -> QAAnswer:
    series = data[col].dropna().astype(str)
    counts = series.value_counts()
    total = int(counts.sum()) or 1
    table = pd.DataFrame(
        {
            col: counts.index,
            "rows": counts.values.astype(int),
            "share (%)": (100.0 * counts.values / total).round(1),
        }
    ).head(15)
    if len(counts):
        pick_index = -1 if least else 0
        top_value = str(counts.index[pick_index])
        top_count = int(counts.iloc[pick_index])
    else:
        top_value, top_count = "n/a", 0
    label = "Least common" if least else "Most common"
    text = (
        f"`{col}` has **{len(counts):,}** distinct values across {total:,} non-missing rows. "
        f"{label}: **{top_value}** ({top_count:,} rows, {100.0 * top_count / total:.1f}%)."
    )
    return QAAnswer(question=question, answer=text, kind="stat", table=_records(table), rows_matched=total)


def _extreme_row_answer(
    question: str, data: pd.DataFrame, measures: list[str], ascending: bool
) -> QAAnswer | None:
    """The single row with the highest/lowest numeric value (or row-wise sum)."""
    cols = [col for col in measures if col in data.columns]
    if not cols:
        return None
    frame = pd.DataFrame({col: pd.to_numeric(data[col], errors="coerce") for col in cols})
    key = frame.sum(axis=1, min_count=1)
    valid = key.dropna()
    if valid.empty:
        return None
    idx = valid.idxmin() if ascending else valid.idxmax()
    row = data.loc[[idx]]
    label = " + ".join(f"`{col}`" for col in cols)
    value = float(key.loc[idx])
    direction = "lowest" if ascending else "highest"
    text = (
        f"The row with the {direction} {label} is shown below (value **{_num(value)}**, "
        f"out of {len(valid):,} rows with a value)."
    )
    return QAAnswer(
        question=question,
        answer=text,
        kind="list",
        table=_records(row),
        rows_matched=1,
        note="Showing the single matching row.",
    )


def _compare_measures_answer(
    question: str, data: pd.DataFrame, measures: list[str]
) -> QAAnswer | None:
    """Side-by-side stats for two numeric columns ("compare A and B")."""
    cols = [col for col in measures if col in data.columns][:2]
    if len(cols) < 2:
        return None
    left, right = cols
    pair = pd.DataFrame(
        {left: pd.to_numeric(data[left], errors="coerce"), right: pd.to_numeric(data[right], errors="coerce")}
    ).dropna()
    if pair.empty:
        return None
    rows: list[dict[str, Any]] = [{"metric": "rows", left: int(len(pair)), right: int(len(pair))}]
    for metric, label in (
        ("mean", "mean"),
        ("median", "median"),
        ("sum", "sum"),
        ("min", "min"),
        ("max", "max"),
    ):
        rows.append(
            {
                "metric": label,
                left: round(float(getattr(pair[left], metric)()), 3),
                right: round(float(getattr(pair[right], metric)()), 3),
            }
        )
    left_mean = float(pair[left].mean())
    right_mean = float(pair[right].mean())
    left_name = "`" + left + "`"
    right_name = "`" + right + "`"
    if abs(left_mean - right_mean) < 1e-12:
        relation = "they have the same mean"
    else:
        higher, lower = (left_name, right_name) if left_mean > right_mean else (right_name, left_name)
        relation = f"{higher} is higher on average"
    text = (
        f"Comparing {left_name} and {right_name} across {len(pair):,} rows where both have values: "
        f"{left_name} mean **{_num(left_mean)}**, {right_name} mean **{_num(right_mean)}** "
        f"({relation})."
    )
    return QAAnswer(question=question, answer=text, kind="stat", table=rows, rows_matched=len(pair))


_ENTITY_NOUN_STOP = (
    r"rows?|records?|entries|entry|observations?|data\s*points?|matches?|games?|fixtures?|"
    r"orders?|transactions?|items?|events?|columns?|fields?|variables?|features?"
)


def _distinct_entity_answer(question: str, data: pd.DataFrame, profile: DatasetProfile) -> QAAnswer | None:
    """Distinct values shared across overlapping columns ("how many unique teams?").

    Some datasets split one entity over two columns (for example home/away team).
    When no column matches the question and two or more categorical columns hold
    mostly the same set of values, report how many distinct values they share.
    """
    ql = question.lower()
    if _m(ql, rf"\b(?:{_ENTITY_NOUN_STOP})\b"):
        return None
    categoricals = [
        c.name for c in profile.columns if c.role == "categorical" and c.name in data.columns
    ]
    sets: dict[str, set[str]] = {}
    for col in categoricals:
        values = data[col].dropna().astype(str).str.strip()
        unique = set(values.unique())
        if len(unique) >= 3:
            sets[col] = unique
    if len(sets) < 2:
        return None
    parent = {col: col for col in sets}

    def find(col: str) -> str:
        while parent[col] != col:
            parent[col] = parent[parent[col]]
            col = parent[col]
        return col

    cols_list = list(sets)
    for i, left in enumerate(cols_list):
        for right in cols_list[i + 1:]:
            inter = len(sets[left] & sets[right])
            union = len(sets[left] | sets[right])
            if union and inter >= 3 and (inter / union) >= 0.5:
                parent[find(right)] = find(left)
    groups: dict[str, list[str]] = {}
    for col in cols_list:
        groups.setdefault(find(col), []).append(col)
    components = [members for members in groups.values() if len(members) >= 2]
    if not components:
        return None
    members = sorted(components[0], key=lambda c: list(data.columns).index(c))
    union_values = set().union(*(sets[col] for col in members))
    names = " and ".join(f"`{col}`" for col in members)
    text = (
        f"{names} together contain **{len(union_values):,}** distinct values "
        f"(across {len(data):,} rows)."
    )
    return QAAnswer(question=question, answer=text, kind="overview", rows_matched=len(union_values))


# ---------------------------------------------------------------------------
# Row listings ("top N ... by <column>", "sorted by <column>")
# ---------------------------------------------------------------------------

_LISTING_TAIL = r"(?=\s+(?:where|with|having|if|whose|for)\b|[?.!]*\s*$)"


def _parse_listing(
    question: str,
    variants: list[tuple[str, str]],
    numeric_cols: set[str],
) -> tuple[str, bool, int, str] | None:
    """Detect a row-listing request; return (sort_col, ascending, n, cleaned_question)."""
    q = question.strip().rstrip("?.! ")
    ql = q.lower()
    if not re.search(r"\b(top|bottom|first|last|sorted|order(?:ed)?\s+by|list)\b", ql):
        return None

    # "top 10 customers by monthly_charges where ..."
    top_match = re.search(
        r"\b(top|bottom|first|last)\s+(\d+)\s+[\w\s]*?\bby\s+(.+?)" + _LISTING_TAIL,
        q,
        flags=re.I,
    )
    if top_match:
        tail = top_match.group(3)
        # "Top 5 locations by average price" is a grouped comparison, not a row list.
        if _m(tail, r"\b(average|avg|mean|median|sum|total|std|rate|rates|share|percentage|percent|proportion|count|counts)\b"):
            return None
        sort_col = _find_column(tail, variants, allowed=numeric_cols)
        if sort_col is None:
            return None
        asc = top_match.group(1).lower() in ("bottom", "last")
        n = max(1, min(int(top_match.group(2)), 50))
        cleaned = (q[: top_match.start()] + q[top_match.end():]).strip()
        return sort_col, asc, n, cleaned

    # "sorted by monthly_charges [asc|desc]" / "order by ..."
    sort_match = re.search(
        r"\b(?:sorted|ordered|order(?:ed)?)\s+by\s+(.+?)" + _LISTING_TAIL,
        q,
        flags=re.I,
    )
    if sort_match:
        tail = sort_match.group(1)
        sort_col = _find_column(tail, variants, allowed=numeric_cols)
        if sort_col is None:
            return None
        asc = not _m(tail, r"\b(desc|descending)\b")
        count_match = re.search(r"\btop\s+(\d+)\b", ql) or re.search(r"\b(\d+)\s+rows?\b", ql)
        n = max(1, min(int(count_match.group(1)), 50)) if count_match else 10
        cleaned = (q[: sort_match.start()] + q[sort_match.end():]).strip()
        return sort_col, asc, n, cleaned
    return None


def _listing_answer(
    question: str,
    data: pd.DataFrame,
    conditions: list[Condition] | None,
    listing: tuple[str, bool, int, str],
) -> QAAnswer | None:
    sort_col, asc, n, _cleaned = listing
    if sort_col not in data.columns:
        return None
    if conditions:
        mask = _apply_conditions(data, conditions)
        if mask is None:
            return None
        subset = data.loc[mask]
    else:
        subset = data
    matched = int(len(subset))
    cond_text = _describe_conditions(conditions) if conditions else None
    if matched == 0:
        return QAAnswer(
            question=question,
            answer=f"No rows match {cond_text} (out of {len(data):,} rows).",
            kind="list",
            rows_matched=0,
        )
    key = pd.to_numeric(subset[sort_col], errors="coerce")
    ordered = (
        subset.assign(__sort_key=key)
        .sort_values("__sort_key", ascending=asc, kind="mergesort", na_position="last")
        .drop(columns="__sort_key")
    )
    shown = ordered.head(n)
    direction = "lowest" if asc else "highest"
    left = f" matching {cond_text}" if cond_text else ""
    answer = (
        f"Showing {len(shown)} row(s){left} with the {direction} `{sort_col}` values "
        f"(out of {matched:,} matching rows, {len(data):,} total)."
    )
    note = f"Filter applied: {cond_text}. " if cond_text else ""
    note += (
        f"Sorted by `{sort_col}` {'ascending' if asc else 'descending'}; "
        f"showing {len(shown)} of {matched:,} row(s)."
    )
    return QAAnswer(
        question=question,
        answer=answer,
        kind="list",
        table=_records(shown),
        rows_matched=matched,
        note=note,
    )


# ---------------------------------------------------------------------------
# Offline charts from rule answers
# ---------------------------------------------------------------------------

def _wants_chart(text: str) -> bool:
    return _m(text, _CHART_WORDS)


def _wants_pie(text: str) -> bool:
    return _m(text, r"\b(pie|donut|doughnut)(?:\s+chart)?s?\b")


def _short_label(label: Any, limit: int = 22) -> str:
    text = str(label)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _figure_to_png(figure: Any) -> bytes:
    buffer = io.BytesIO()
    figure.tight_layout()
    figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def _value_text(value: float, value_label: str) -> str:
    if "%" in value_label:
        return f"{value:.1f}%"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:,.1f}"
    return f"{value:.2f}"


def _style_chart_axes(ax: Any, grid_axis: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)


def _bar_chart_png(labels: list[str], values: list[float], title: str, value_label: str) -> bytes:
    pairs = list(zip(labels, values))
    if len(pairs) > 20:
        pairs = sorted(pairs, key=lambda item: item[1], reverse=True)[:20]
    labels = [_short_label(label) for label, _ in pairs]
    values = [float(value) for _, value in pairs]
    horizontal = len(labels) > 7 or any(len(label) > 12 for label in labels)
    top = max(values) if values else 1.0
    top = top if top > 0 else 1.0
    if horizontal:
        figure, ax = plt.subplots(figsize=(6.6, max(2.8, 0.4 * len(labels) + 1.1)), dpi=140)
        bars = ax.barh(labels[::-1], values[::-1], color="#2563EB", height=0.62)
        for bar, value in zip(bars, values[::-1]):
            ax.text(
                bar.get_width() + top * 0.015,
                bar.get_y() + bar.get_height() / 2,
                _value_text(value, value_label),
                va="center",
                fontsize=8.5,
                color="#334155",
            )
        ax.set_xlim(0, top * 1.24)
        ax.set_xlabel(value_label, fontsize=9, color="#475569")
        _style_chart_axes(ax, "x")
    else:
        figure, ax = plt.subplots(figsize=(6.6, 3.2), dpi=140)
        bars = ax.bar(labels, values, color="#2563EB", width=0.62)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + top * 0.02,
                _value_text(value, value_label),
                ha="center",
                fontsize=8.5,
                color="#334155",
            )
        ax.set_ylim(0, top * 1.22)
        ax.set_ylabel(value_label, fontsize=9, color="#475569")
        _style_chart_axes(ax, "y")
        if any(len(label) > 6 for label in labels):
            ax.tick_params(axis="x", rotation=18)
    ax.set_title(title, fontsize=10.5, color="#0F172A", loc="left", pad=10)
    return _figure_to_png(figure)


def _pie_chart_png(labels: list[str], values: list[float], title: str, value_label: str) -> bytes:
    pairs = [
        (str(label), float(value))
        for label, value in zip(labels, values)
        if float(value) > 0 and np.isfinite(float(value))
    ]
    if not pairs:
        raise ValueError("Pie chart needs positive values.")
    pairs.sort(key=lambda item: item[1], reverse=True)
    if len(pairs) > 12:
        rest = sum(value for _, value in pairs[11:])
        pairs = pairs[:11] + [("Other", rest)]
    labels = [_short_label(label, 24) for label, _ in pairs]
    values = [value for _, value in pairs]
    total = sum(values) or 1.0
    palette = [
        "#2563EB", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#06B6D4",
        "#EC4899", "#84CC16", "#F97316", "#6366F1", "#14B8A6", "#94A3B8",
    ]
    figure, ax = plt.subplots(figsize=(6.6, 3.6), dpi=140)
    wedges, _ = ax.pie(
        values,
        colors=palette[: len(values)],
        startangle=90,
        counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 1.4},
    )
    legend_labels = [
        f"{label} — {value:,.0f} ({100.0 * value / total:.1f}%)"
        if abs(value - round(value)) < 1e-9
        else f"{label} — {value:,.2f} ({100.0 * value / total:.1f}%)"
        for label, value in zip(labels, values)
    ]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=8.5,
        title=value_label,
        title_fontsize=8.5,
    )
    ax.set_title(title, fontsize=10.5, color="#0F172A", loc="left", pad=10)
    ax.axis("equal")
    return _figure_to_png(figure)


def _hist_chart_png(values: pd.Series, column: str) -> bytes:
    bins = int(min(30, max(8, len(values) ** 0.5)))
    figure, ax = plt.subplots(figsize=(6.6, 3.0), dpi=140)
    ax.hist(values, bins=bins, color="#2563EB", edgecolor="white", linewidth=0.7)
    ax.set_title(
        f"Distribution of {_short_label(column, 40)}",
        fontsize=10.5,
        color="#0F172A",
        loc="left",
        pad=10,
    )
    ax.set_xlabel(_short_label(column, 40), fontsize=9, color="#475569")
    ax.set_ylabel("Rows", fontsize=9, color="#475569")
    _style_chart_axes(ax, "y")
    return _figure_to_png(figure)


def _grouped_hist_chart_png(frame: pd.DataFrame, value_col: str, group_col: str) -> bytes:
    """Small multiples of a histogram, one panel per group (largest groups first)."""
    counts = frame.groupby(group_col)[value_col].count().sort_values(ascending=False)
    groups = list(counts.index[:4])
    n_panels = len(groups)
    cols = 2 if n_panels > 1 else 1
    rows = (n_panels + cols - 1) // cols
    figure, axes = plt.subplots(rows, cols, figsize=(6.6 * cols / 2 + 0.6, 2.5 * rows + 0.5), dpi=140, squeeze=False)
    edges = np.histogram_bin_edges(
        frame[value_col].astype(float).to_numpy(), bins=int(min(20, max(8, len(frame) ** 0.5)))
    )
    palette = ["#2563EB", "#F59E0B", "#10B981", "#8B5CF6"]
    for index, group in enumerate(groups):
        ax = axes[index // cols][index % cols]
        values = frame.loc[frame[group_col] == group, value_col].astype(float)
        ax.hist(values, bins=edges, color=palette[index % len(palette)], edgecolor="white", linewidth=0.7)
        ax.set_title(
            f"{_short_label(group_col, 18)} = {_short_label(group, 22)} (n={len(values)})",
            fontsize=9,
            color="#0F172A",
            loc="left",
        )
        ax.tick_params(labelsize=7.5)
        _style_chart_axes(ax, "y")
    for index in range(n_panels, rows * cols):
        axes[index // cols][index % cols].axis("off")
    figure.suptitle(f"Distribution of {_short_label(value_col, 40)} by {_short_label(group_col, 30)}", fontsize=10.5, x=0.01, ha="left")
    return _figure_to_png(figure)


def _pick_chart_value_column(frame: pd.DataFrame, question_lower: str) -> tuple[str, str] | None:
    """Choose which numeric column of a rule-result table to plot."""
    numeric_cols = [str(c) for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if not numeric_cols:
        return None
    if _m(question_lower, _RATE_WORDS):
        for col in numeric_cols:
            lowered = col.lower()
            if any(token in lowered for token in ("rate", "share", "%")):
                return col, col
        # Cross-tab tables have one percentage column per class ("draw", "home").
        for col in numeric_cols:
            if f" {_norm(col).strip()} " in _norm(question_lower):
                return col, f"{col} share (%)"
    agg = _detect_agg(question_lower)
    prefixes = {
        "mean": ("mean", "avg", "average"),
        "median": ("median",),
        "sum": ("sum",),
        "max": ("max",),
        "min": ("min",),
        "std": ("std",),
    }
    if agg in prefixes:
        for col in numeric_cols:
            if col.lower().startswith(prefixes[agg]):
                return col, col
    if "rows" in numeric_cols and _m(question_lower, r"\b(rows?|count|counts|number of|how many|frequency|matches?|games?)\b"):
        return "rows", "Rows"
    non_rows = [col for col in numeric_cols if col.lower() != "rows"]
    if len(non_rows) == 1:
        return non_rows[0], non_rows[0]
    if "rows" in numeric_cols:
        return "rows", "Rows"
    for col in numeric_cols:
        lowered = col.lower()
        if any(token in lowered for token in ("rate", "share", "%")):
            return col, col
    return numeric_cols[0], numeric_cols[0]


def _rule_charts(
    data: pd.DataFrame,
    profile: DatasetProfile,
    question: str,
    answer: QAAnswer,
    info: dict[str, Any] | None,
) -> list[bytes]:
    """Build a PNG chart for a rule answer when the user asked to plot/visualise it."""
    if not _wants_chart(question):
        return []
    ql = question.lower()
    pie = _wants_pie(question)
    charts: list[bytes] = []
    try:
        # Numeric distributions come first: "histogram of X", "histogram of X by group",
        # "distribution of X for <value>" all get a histogram (small multiples when
        # grouped, restricted to matching rows when filtered).
        if pie or _m(ql, r"\b(distribution|histogram|hist|spread|density)\b"):
            numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & set(
                map(str, data.columns)
            )
            variants = _column_variants([str(c) for c in data.columns])
            col = _find_column(question, variants, allowed=numeric_cols)
            if (
                col is None
                and info is not None
                and info["task"] == "regression"
                and info["name"] in numeric_cols
            ):
                col = info["name"]
            if col is not None:
                group_col = _detect_group_column(question, variants, profile, info, set(map(str, data.columns)))
                series = pd.to_numeric(data[col], errors="coerce")
                if group_col is not None and group_col != col and group_col in data.columns:
                    work = pd.DataFrame({col: series, group_col: data[group_col]}).dropna()
                    if len(work):
                        charts.append(_grouped_hist_chart_png(work, col, group_col))
                        return charts
                else:
                    value_filters = _value_matches(question, data, profile, variants, numeric_cols)
                    if value_filters:
                        mask, _cond = _value_condition_mask(data, value_filters)
                        if mask is not None:
                            series = series[mask]
                    values = series.dropna().astype(float)
                    if len(values):
                        charts.append(_hist_chart_png(values, col))
                        return charts
        distribution_table = bool(
            answer.table
            and answer.kind == "filter"
            and "class" in answer.table[0]
            and set(map(str, answer.table[0].keys())) <= {"class", "rows", "share (%)"}
        )
        if answer.table and (answer.kind in ("group", "target", "stat") or distribution_table):
            frame = pd.DataFrame(answer.table)
            if len(frame) >= 1:
                label_col = next(
                    (str(c) for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])),
                    str(frame.columns[0]),
                )
                picked = _pick_chart_value_column(frame, ql)
                if picked is not None:
                    value_col, value_label = picked
                    numeric_values = pd.to_numeric(frame[value_col], errors="coerce").fillna(0).tolist()
                    pairs = [
                        (str(label), float(value))
                        for label, value in zip(frame[label_col].tolist(), numeric_values)
                    ]
                    if pairs and any(abs(value) > 0 for _, value in pairs):
                        labels = [label for label, _ in pairs]
                        values = [value for _, value in pairs]
                        title = f"{value_label} by {label_col}"
                        if pie and any(value > 0 for value in values):
                            charts.append(_pie_chart_png(labels, values, title=title, value_label=value_label))
                        else:
                            charts.append(_bar_chart_png(labels, values, title=title, value_label=value_label))
                        return charts
    except Exception:
        return charts
    return charts


def _try_parse_dates(series: pd.Series) -> pd.Series | None:
    """Return a datetime series when a text column mostly contains dates/times."""
    if pd.api.types.is_numeric_dtype(series):
        return None
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    non_null = series.dropna()
    if len(non_null) == 0:
        return None
    sample = non_null.astype(str).head(20)
    if not sample.str.contains(r"[-/:]", regex=True).any():
        return None
    try:
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    except Exception:
        return None
    if parsed.notna().sum() / len(non_null) >= 0.85:
        return parsed
    return None


def _date_range_answer(question: str, data: pd.DataFrame, variants: list[tuple[str, str]]) -> QAAnswer | None:
    date_cols: list[tuple[str, pd.Series]] = []
    for raw_col in data.columns:
        parsed = _try_parse_dates(data[raw_col])
        if parsed is not None and parsed.notna().any():
            date_cols.append((str(raw_col), parsed))
    if not date_cols:
        return None
    mentioned = [col for col in date_cols if _find_column(question, variants, allowed={col[0]}) is not None]
    chosen = mentioned or date_cols
    rows: list[dict[str, Any]] = []
    parts: list[str] = []
    for col, parsed in chosen:
        valid = parsed.dropna()
        earliest, latest = valid.min(), valid.max()
        rows.append(
            {
                "column": col,
                "earliest": earliest.isoformat(sep=" "),
                "latest": latest.isoformat(sep=" "),
                "rows": int(len(valid)),
            }
        )
        parts.append(f"`{col}`: **{earliest.isoformat(sep=' ')}** to **{latest.isoformat(sep=' ')}** ({len(valid):,} rows)")
    text = "Date range" + ("s" if len(chosen) > 1 else "") + " in the dataset: " + "; ".join(parts) + "."
    return QAAnswer(question=question, answer=text, kind="stat", table=rows)


def _target_answer(
    question: str, info: dict[str, Any] | None, modeling: ModelingResult | None
) -> QAAnswer:
    if info is None:
        return QAAnswer(
            question=question,
            answer=(
                "No prediction target is set for this analysis. Choose a target column in the sidebar "
                "before pressing **Analyze dataset** to train and compare models."
            ),
            kind="overview",
        )
    target = info["name"]
    if info["task"] == "classification":
        classes = info.get("classes") or []
        text = (
            f"The prediction target is `{target}` (classification) with **{len(classes)}** classes: "
            + ", ".join(f"`{c}`" for c in classes)
            + "."
        )
    else:
        stats = info.get("summary") or {}
        text = (
            f"The prediction target is `{target}` (regression). Mean {_num(stats.get('mean'))}, "
            f"median {_num(stats.get('median'))}, range {_num(stats.get('min'))} to {_num(stats.get('max'))}."
        )
    if modeling is not None and modeling.best() is not None:
        best = modeling.best()
        assert best is not None
        text += (
            f" Best model: **{best.name}** ({modeling.metric_label} "
            f"{_fmt_score(best.cv_mean)} in cross-validation)."
        )
    return QAAnswer(question=question, answer=text, kind="overview")


def _summary_answer(
    question: str,
    profile: DatasetProfile,
    info: dict[str, Any] | None,
    modeling: ModelingResult | None,
) -> QAAnswer:
    roles: dict[str, int] = {}
    for col in profile.columns:
        roles[col.role] = roles.get(col.role, 0) + 1
    role_text = ", ".join(f"{count} {role}" for role, count in sorted(roles.items()))
    missing_cells = sum(col.missing_count for col in profile.columns)
    total_cells = max(1, profile.n_rows * profile.n_columns)
    lines = [
        f"This dataset has **{profile.n_rows:,}** rows and **{profile.n_columns}** columns ({role_text}).",
        f"- Missing cells: {100.0 * missing_cells / total_cells:.1f}% ({missing_cells:,}); "
        f"duplicate rows: {profile.duplicate_rows:,}.",
    ]
    if info is not None:
        task_label = "classification" if info["task"] == "classification" else "regression"
        lines.append(f"- Prediction target: `{info['name']}` ({task_label}).")
        if modeling is not None and modeling.best() is not None:
            best = modeling.best()
            assert best is not None
            lines.append(
                f"- Best model: **{best.name}** ({modeling.metric_label} {_fmt_score(best.cv_mean)})."
            )
    numeric = [col.name for col in profile.columns if col.role == "numeric"][:3]
    categorical = [col.name for col in profile.columns if col.role == "categorical"][:3]
    if numeric:
        lines.append("- Numeric columns include: " + ", ".join(f"`{c}`" for c in numeric) + ".")
    if categorical:
        lines.append("- Categorical columns include: " + ", ".join(f"`{c}`" for c in categorical) + ".")
    return QAAnswer(question=question, answer="\n".join(lines), kind="overview")


def _missing_rows_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
) -> QAAnswer | None:
    """List rows with missing values when the user asks to show/list them."""
    ql = question.lower()
    if not _m(ql, r"\b(show|list|display|find|see|give me|rows?|records?)\b"):
        return None
    if not _m(ql, r"\b(missing|nulls?|null|empty|blank|nan)\b"):
        return None
    if _m(ql, r"\b(columns?|fields?|variables?)\b"):
        return None
    mentioned = [
        col for col in _find_columns_in_order(question, variants, allowed=set(map(str, data.columns)))
    ]
    if mentioned:
        mask = data[mentioned].isna().any(axis=1)
        scope = " or ".join(f"`{col}`" for col in mentioned)
        what = f"missing values in {scope}"
    else:
        mask = data.isna().any(axis=1)
        what = "any missing value"
    matched = int(mask.sum())
    shown = data.loc[mask].head(50)
    if matched == 0:
        return QAAnswer(
            question=question,
            answer=f"No rows with {what} (out of {len(data):,} rows).",
            kind="list",
            rows_matched=0,
        )
    note = f"Rows with {what}."
    if matched > len(shown):
        note += f" Showing the first {len(shown)} of {matched:,} matching rows."
    return QAAnswer(
        question=question,
        answer=f"Showing {len(shown):,} of {matched:,} rows with {what} (out of {len(data):,} rows).",
        kind="list",
        table=_records(shown),
        rows_matched=matched,
        note=note,
    )


def _future_rows_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    info: dict[str, Any] | None,
    variants: list[tuple[str, str]],
    numeric_cols: set[str],
) -> QAAnswer | None:
    """Show rows whose prediction target is blank ("future fixtures", "upcoming matches")."""
    ql = question.lower()
    if not _m(ql, r"\b(future|upcoming|unplayed|unresolved|pending|not yet played|yet to be played|to be played)\b"):
        return None
    if not _m(ql, r"\b(show|list|display|find|see|give me|what are|which are|fixtures?|matches?|games?|rows?)\b"):
        return None
    if info is None or "name" not in info or info["name"] not in data.columns:
        return None
    target = info["name"]
    unresolved = data[target].isna()
    if not unresolved.any():
        return QAAnswer(
            question=question,
            answer=f"No rows have a blank `{target}`, so there are no future/unresolved rows to show.",
            kind="list",
            rows_matched=0,
        )
    matches = _value_matches(question, data, profile, variants, numeric_cols)
    matches = _restrict_matches_by_column_scope(question, matches, data)
    mask = unresolved
    cond_text = ""
    if matches:
        value_mask, cond_text = _value_condition_mask(data, matches)
        if value_mask is not None:
            mask = mask & value_mask
    matched = int(mask.sum())
    if matched == 0:
        return QAAnswer(
            question=question,
            answer=f"No future/unresolved rows match {cond_text or 'the question'} (out of {len(data):,} rows).",
            kind="list",
            rows_matched=0,
        )
    shown = data.loc[mask].head(50)
    left = f" where {cond_text}" if cond_text else ""
    note = f"Filter applied: `{target}` is blank" + (f" and {cond_text}." if cond_text else ".")
    if matched > len(shown):
        note += f" Showing the first {len(shown)} of {matched:,} matching rows."
    return QAAnswer(
        question=question,
        answer=f"Showing {len(shown):,} of {matched:,} future/unresolved rows{left} (where `{target}` is blank), out of {len(data):,} total.",
        kind="list",
        table=_records(shown),
        rows_matched=matched,
        note=note,
    )


_PREDICTION_PIPELINE_CACHE: dict[tuple[Any, ...], Any] = {}


def _is_prediction_request(question: str) -> bool:
    """True for requests to *make* a prediction, not questions about past predictions.

    "predict the result for A vs B", "forecast upcoming matches" and "what if X is 1"
    are prediction requests; "what percentage of predictions were correct" or
    "show incorrect predictions" are about an existing flag column and must not be
    routed here just because they contain the word "predictions".
    """
    ql = question.lower()
    if _m(
        ql,
        r"\b(who will win|who wins|which team will win|will win|what if|"
        r"probability of (?:a|an|the)?\s*\w*\s*(?:win|victory|draw|loss|outcome))\b",
    ):
        return True
    if _m(ql, r"\b(predict|predicts|predicting|forecast|forecasting)\b"):
        return True
    if _m(
        ql,
        r"\b(?:make|making|give me|generate|run|produce|create)\s+(?:me\s+)?(?:a\s+|some\s+|new\s+)?"
        r"(?:predictions?|forecasts?|predicted results?)\b",
    ):
        return True
    return False


_VS_LEFT_STOP = {
    "for", "the", "a", "an", "of", "match", "matches", "fixture", "fixtures", "game", "games",
    "between", "predict", "predicts", "prediction", "predictions", "forecast", "outcome", "result",
    "results", "who", "will", "win", "wins", "and", "to", "in", "on", "at", "probability", "what",
    "if", "make", "show", "give", "me", "please", "next", "upcoming", "future", "against",
}
_VS_RIGHT_STOP = {
    "in", "for", "on", "at", "who", "what", "with", "and", "please", "if", "next", "upcoming",
    "future", "match", "matches", "fixture", "fixtures", "game", "games", "win", "wins", "will",
    "probability", "to",
}


def _vs_sides(question: str) -> tuple[str, str] | None:
    """Return the two names in an "A vs B" / "A versus B" phrase."""
    vs_match = re.search(r"\b(?:vs\.?|versus)\b", question, flags=re.I)
    if vs_match is None:
        return None
    left_tokens = re.findall(r"[A-Za-z0-9][\w'.-]*", question[: vs_match.start()])
    right_tokens = re.findall(r"[A-Za-z0-9][\w'.-]*", question[vs_match.end():])
    left: list[str] = []
    for token in reversed(left_tokens):
        if token.lower() in _VS_LEFT_STOP:
            break
        left.append(token)
        if len(left) == 3:
            break
    right: list[str] = []
    for token in right_tokens:
        if token.lower() in _VS_RIGHT_STOP:
            break
        right.append(token)
        if len(right) == 3:
            break
    if not left or not right:
        return None
    return " ".join(reversed(left)), " ".join(right)


def _fuzzy_category_match(
    phrase: str, columns: list[str], data: pd.DataFrame
) -> tuple[list[str], dict[str, str]] | None:
    """Match a free-text name to stored category values across columns.

    "Manchester City" matches a stored "Man City" through exact word overlap
    (city) plus a shared prefix (man-). Returns the matching columns and the
    actual stored value per column, or None when nothing matches well enough.
    """
    words = [word for word in re.findall(r"[a-z0-9]+", phrase.lower()) if len(word) >= 2]
    if not words:
        return None
    best_score = 0.0
    best_cols: list[str] = []
    named_values: dict[str, str] = {}
    for col in columns:
        if col not in data.columns:
            continue
        series = data[col].dropna()
        if series.empty:
            continue
        values = series.astype(str).str.strip()
        if values.nunique() > 200:
            continue
        col_score = 0.0
        col_value: str | None = None
        phrase_norm = " ".join(words)
        for value in values.unique():
            value_norm = _norm(value).strip()
            value_words = value_norm.split()
            if not value_words:
                continue
            if value_norm == phrase_norm:
                score = 1.0
            else:
                points = 0.0
                for word in words:
                    for value_word in value_words:
                        if word == value_word:
                            points += 2.0
                        elif (
                            len(word) >= 4
                            and len(value_word) >= 3
                            and (word.startswith(value_word) or value_word.startswith(word))
                        ):
                            points += 1.0
                score = points / float(len(words) + len(value_words))
            if score > col_score:
                col_score = score
                col_value = str(value)
        if col_value is not None and col_score >= 0.6:
            if col_score > best_score + 1e-9:
                best_score = col_score
                best_cols = [col]
                named_values = {col: col_value}
            elif abs(col_score - best_score) <= 1e-9:
                best_cols.append(col)
                named_values[col] = col_value
    if not best_cols:
        return None
    return best_cols, named_values


def _extract_prediction_overrides(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    base_variants: list[tuple[str, str]],
    numeric_cols: set[str],
    feature_set: set[str],
    target_name: str,
) -> dict[str, Any]:
    """Feature values stated in a prediction request.

    Explicit numeric assignments ("pHome = 0.5") are parsed directly. Category
    values are matched against the data; when two values belong to the same
    set of columns (e.g. "Arsenal vs Chelsea" and the ``home``/``away``
    columns) they are assigned in mention order using the column order.
    """
    ql = question.lower()
    overrides: dict[str, Any] = {}
    for feature in sorted(feature_set):
        if feature not in numeric_cols or not pd.api.types.is_numeric_dtype(data[feature]):
            continue
        names = sorted({v for v, c in base_variants if c == feature}, key=len, reverse=True)
        for name in names:
            match = re.search(
                rf"(?<![a-z0-9]){re.escape(name)}\s*(?:=|==|:|\bis\b|\bto\b)?\s*(-?\d+(?:\.\d+)?)\b",
                ql,
            )
            if match:
                overrides[feature] = float(match.group(1))
                break

    matches = _reduce_target_value_matches(
        _value_matches(question, data, profile, base_variants, numeric_cols), target_name, question
    )
    padded = _norm(question)
    candidates: list[tuple[int, str, list[str]]] = []
    matched_phrases: set[str] = set()
    for phrase, cols in matches:
        feature_cols = [col for col in cols if col in feature_set]
        if not feature_cols:
            continue
        pos = padded.find(f" {phrase} ")
        if pos < 0:
            pos = 10_000 + len(candidates)
        candidates.append((pos, phrase, feature_cols))
        matched_phrases.add(phrase)
    candidates.sort(key=lambda item: item[0])

    # "A vs B" fixtures: if one side is not an exact stored value (e.g. the user
    # writes "Manchester City" but the column stores "Man City"), fuzzy-match it
    # against the categorical feature columns the other side points at.
    resolved: dict[tuple[str, str], str] = {}
    sides = _vs_sides(question)
    if sides is not None:
        categorical_features = [
            str(col)
            for col in data.columns
            if str(col) in feature_set and not pd.api.types.is_numeric_dtype(data[col])
        ]
        for side in sides:
            side_norm = _norm(side).strip()
            if not side_norm:
                continue
            # A side with extra words ("Cedar Falls City") may first have matched a
            # shorter stored value inside it ("Cedar Falls"). Replace that partial
            # match with the whole side so both sides of "A vs B" stay aligned.
            if side_norm in matched_phrases:
                candidates = [
                    item
                    for item in candidates
                    if not (item[1] != side_norm and f" {item[1]} " in f" {side_norm} ")
                ]
                continue
            fuzzy = _fuzzy_category_match(side, categorical_features, data)
            if fuzzy is None:
                continue
            candidates = [
                item
                for item in candidates
                if not (item[1] != side_norm and f" {item[1]} " in f" {side_norm} ")
            ]
            cols, named_values = fuzzy
            for col, value in named_values.items():
                resolved[(side_norm, col)] = value
            pos = padded.find(f" {side_norm} ")
            if pos < 0:
                pos = question.lower().find(side.lower())
            candidates.append((pos, side_norm, cols))
    candidates.sort(key=lambda item: item[0])

    def _value_for(col: str, phrase: str) -> Any:
        if (phrase, col) in resolved:
            return resolved[(phrase, col)]
        return _actual_category_value(data, col, phrase)

    order = {str(col): index for index, col in enumerate(data.columns)}
    pair_groups: dict[tuple[str, ...], list[tuple[int, str, list[str]]]] = {}
    for item in candidates:
        _pos, _phrase, feature_cols = item
        if len(feature_cols) == 1:
            overrides[feature_cols[0]] = _value_for(feature_cols[0], item[1])
        else:
            key = tuple(sorted(feature_cols, key=lambda col: order.get(col, 0)))
            pair_groups.setdefault(key, []).append(item)
    for key, items in pair_groups.items():
        if len(items) < 2:
            continue
        for col, (_pos, phrase, _cols) in zip(key, items):
            if col not in overrides:
                overrides[col] = _value_for(col, phrase)
    return overrides


def _overrides_mask(data: pd.DataFrame, overrides: dict[str, Any]) -> pd.Series:
    if not overrides:
        return pd.Series(True, index=data.index)
    conditions = [Condition(col, "=", value) for col, value in overrides.items() if col in data.columns]
    mask = _apply_conditions(data, conditions) if conditions else pd.Series(True, index=data.index)
    return mask if mask is not None else pd.Series(False, index=data.index)


def _prediction_feature_frame(frame: pd.DataFrame, features: list[str], numeric: set[str]) -> pd.DataFrame:
    work = frame.reindex(columns=features).copy()
    for col in features:
        if col in numeric:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = work[col].map(
                lambda value: None if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
            )
    return work


def _prediction_data_fingerprint(data: pd.DataFrame, columns: list[str]) -> int:
    try:
        present = [col for col in columns if col in data.columns]
        return int(pd.util.hash_pandas_object(data[present].astype(str), index=False).sum())
    except Exception:
        return len(data) * 100_003 + len(columns)


def _fit_prediction_fallback(
    data: pd.DataFrame,
    target: str,
    task_type: str,
    features: list[str],
) -> Any:
    """Fit a quick model using only features available for the requested prediction."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.pipeline import Pipeline

    from .modeling import _build_preprocessor

    key = (
        target,
        task_type,
        tuple(features),
        _prediction_data_fingerprint(data, features + [target]),
    )
    if key in _PREDICTION_PIPELINE_CACHE:
        return _PREDICTION_PIPELINE_CACHE[key]
    train = data.loc[data[target].notna(), features + [target]].copy()
    numeric = {col for col in features if pd.api.types.is_numeric_dtype(data[col])}
    categorical = [col for col in features if col not in numeric]
    numeric_list = [col for col in features if col in numeric]
    work = _prediction_feature_frame(train, features, numeric)
    if task_type == "classification":
        y = train[target].astype(str)
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=1,
        )
    else:
        y = pd.to_numeric(train[target], errors="coerce")
        valid = y.notna()
        work = work.loc[valid]
        y = y.loc[valid].astype(float)
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=1,
        )
    if len(work) < 4:
        raise ValueError(f"not enough rows with a known `{target}` value to train a prediction model")
    pipeline = Pipeline(
        [("prep", _build_preprocessor(numeric_list, categorical, len(work))), ("model", model)]
    )
    pipeline.fit(work, y)
    if len(_PREDICTION_PIPELINE_CACHE) > 24:
        _PREDICTION_PIPELINE_CACHE.clear()
    _PREDICTION_PIPELINE_CACHE[key] = pipeline
    return pipeline


def _prediction_answer(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    info: dict[str, Any] | None,
    modeling: ModelingResult | None,
    base_variants: list[tuple[str, str]],
    variants: list[tuple[str, str]],
    numeric_cols: set[str],
    aliases: list[tuple[str, str]],
) -> QAAnswer | None:
    """Answer prediction requests offline with the trained pipeline (or a leakage-safe fallback)."""
    if not _is_prediction_request(question):
        return None
    if modeling is None or info is None:
        return None
    ql = question.lower()

    # Which target? Default is the analysis target; a named numeric measure
    # ("predict homeGoals for ...") trains a quick regression model for that column.
    target = info["name"]
    requested_measures = [col for col in _measure_columns(question, numeric_cols, variants) if col in data.columns]
    # Only switch targets when the measure is what is being predicted ("predict homeGoals
    # for ..."), not when it is an input ("what if pHome is 0.5 for ...").
    for candidate in requested_measures:
        if candidate == target:
            continue
        names = sorted({v for v, c in variants if c == candidate}, key=len, reverse=True)
        if any(
            re.search(
                rf"\b(?:predict|forecast|estimate|what will|what would)\s+(?:the\s+)?"
                rf"(?:value\s+of\s+|number\s+of\s+)?{re.escape(name)}\b",
                ql,
            )
            for name in names
        ):
            target = candidate
            break
    if target not in data.columns:
        return None
    target_is_numeric = pd.api.types.is_numeric_dtype(data[target]) and profile.column(target) is not None and profile.column(target).role == "numeric"
    if target == modeling.target:
        task_type = modeling.task_type
    else:
        task_type = "regression" if target_is_numeric else "classification"
    if task_type == "classification":
        target_series = data[target].dropna().astype(str)
        if target_series.nunique() < 2 or target_series.nunique() > 50:
            return None

    feature_set = {f for f in modeling.features if f in data.columns and f != target}
    overrides = _extract_prediction_overrides(
        question, data, profile, base_variants, numeric_cols, feature_set, target
    )

    # Features that are entirely blank on unplayed/unresolved rows cannot be used
    # for those predictions (typical example: post-match columns such as goals).
    blank_mask = data[target].isna()
    unavailable: set[str] = set()
    if blank_mask.any():
        blank_rows = data.loc[blank_mask]
        unavailable = {f for f in feature_set if blank_rows[f].isna().all()}
    available = [f for f in modeling.features if f in feature_set and f not in unavailable]

    all_intent = bool(
        re.search(
            r"\b(all|every|each|future|upcoming|fixtures|matches|games|next|list|table|forecast|"
            r"results|predictions|winner|champions?|league title)\b",
            ql,
        )
    )
    singular = bool(
        re.search(
            r"\b(?:a|an|one|single)\s+(?:future|upcoming)?\s*(?:fixture|match|game|row|order|record|entry)\b",
            ql,
        )
    )
    if singular:
        all_intent = False
    if not overrides:
        # No specific row named: predict all unresolved rows, or just the next one
        # when the question asks for a single future fixture/match/order.
        all_intent = not singular
    singular_fallback = singular and not overrides

    mask = _overrides_mask(data, overrides)
    unresolved = data[target].isna()
    synthesized = False
    rows: pd.DataFrame
    if all_intent:
        candidate_rows = data.loc[mask & (unresolved if unresolved.any() else pd.Series(True, index=data.index))]
        if candidate_rows.empty:
            candidate_rows = data.loc[mask]
        if candidate_rows.empty and overrides:
            candidate_rows = data.loc[mask]
        if candidate_rows.empty:
            synth = {
                col: (data[col].dropna().mode().iloc[0] if not data[col].dropna().empty else None)
                for col in available
                if col not in numeric_cols
            }
            for col in available:
                if col in numeric_cols:
                    synth[col] = pd.to_numeric(data[col], errors="coerce").median()
            synth.update(overrides)
            candidate_rows = pd.DataFrame([synth])
            synthesized = True
        rows = candidate_rows
    else:
        future_rows = data.loc[mask & unresolved] if unresolved.any() else data.iloc[0:0]
        matching_rows = data.loc[mask]
        if not future_rows.empty:
            rows = future_rows.head(1)
        elif not matching_rows.empty:
            rows = matching_rows.tail(1)
        else:
            synth = {}
            for col in available:
                if col in numeric_cols:
                    value = pd.to_numeric(data[col], errors="coerce").median()
                else:
                    non_null = data[col].dropna()
                    value = non_null.mode().iloc[0] if not non_null.empty else None
                synth[col] = value
            synth.update(overrides)
            rows = pd.DataFrame([synth])
            synthesized = True

    # Apply explicit overrides on top of the reference row.
    for col, value in overrides.items():
        if col in rows.columns:
            rows = rows.copy()
            rows[col] = value
        elif col in available:
            rows = rows.copy()
            rows[col] = value

    numeric_features = {col for col in available if pd.api.types.is_numeric_dtype(data[col])}
    model_kind = "analysis"
    if unavailable or task_type != modeling.task_type or target != modeling.target:
        try:
            pipeline = _fit_prediction_fallback(data, target, task_type, available)
        except Exception as exc:  # noqa: BLE001
            return QAAnswer(
                question=question,
                answer=(
                    f"I couldn't train a prediction model for `{target}` on the available columns "
                    f"({str(exc)[:120]})."
                ),
                kind="help",
            )
        model_kind = "fallback"
    else:
        pipeline = getattr(modeling, "fitted_pipeline", None)
        if pipeline is None:
            return None

    try:
        features_frame = _prediction_feature_frame(rows, available, numeric_features)
        predictions = pipeline.predict(features_frame)
        classes: list[str] | None = None
        probabilities: np.ndarray | None = None
        if task_type == "classification" and hasattr(pipeline, "predict_proba"):
            probabilities = np.asarray(pipeline.predict_proba(features_frame))
            classes = [str(c) for c in getattr(pipeline, "classes_", info.get("classes") or [])]
    except Exception as exc:  # noqa: BLE001
        return QAAnswer(
            question=question,
            answer=f"The prediction model could not score that request: {str(exc)[:160]}",
            kind="help",
        )

    # Context columns for the table: first few dataset columns plus any overridden ones.
    context_cols: list[str] = []
    for raw_col in data.columns:
        col = str(raw_col)
        if col == target or col not in rows.columns:
            continue
        if len(context_cols) < 4 or col in overrides:
            if col not in context_cols:
                context_cols.append(col)
    table_frame = rows.reindex(columns=context_cols).copy().reset_index(drop=True) if context_cols else pd.DataFrame(index=range(len(rows)))
    if synthesized:
        for col in context_cols:
            if col not in table_frame.columns:
                table_frame[col] = np.nan
    if task_type == "classification" and probabilities is not None and classes is not None:
        table_frame["prediction"] = [str(p) for p in predictions]
        for index, cls in enumerate(classes):
            table_frame[f"p({cls})"] = np.round(probabilities[:, index], 3)
        if len(rows) == 1:
            row_probs = probabilities[0]
            best_index = int(np.argmax(row_probs))
            predicted = str(predictions[0])
            prob_text = ", ".join(
                f"`{cls}` {100.0 * float(row_probs[i]):.1f}%" for i, cls in enumerate(classes)
            )
            answer = (
                f"Predicted `{target}`: **{predicted}** (highest probability {100.0 * float(row_probs[best_index]):.1f}%). "
                f"Class probabilities: {prob_text}."
            )
        else:
            counts = pd.Series([str(p) for p in predictions]).value_counts()
            summary = ", ".join(f"`{cls}` {int(count)}" for cls, count in counts.items())
            answer = f"Predicted `{target}` for **{len(rows):,}** rows. Most common: {summary}."
    else:
        numeric_predictions = [float(p) for p in predictions]
        table_frame["prediction"] = np.round(numeric_predictions, 3)
        if len(rows) == 1:
            answer = f"Predicted `{target}`: **{numeric_predictions[0]:,.3f}**."
        else:
            values = pd.Series(numeric_predictions)
            answer = (
                f"Predicted `{target}` for **{len(rows):,}** rows: mean **{values.mean():,.3f}**, "
                f"min {values.min():,.3f}, max {values.max():,.3f}."
            )

    notes: list[str] = []
    if model_kind == "analysis":
        notes.append(f"Model: {modeling.best_model or 'fitted pipeline'} trained on `{target}`.")
    else:
        notes.append(
            f"Model: quick Random Forest trained on `{target}` using only the columns available for prediction."
        )
    if unavailable:
        notes.append(
            "Excluded columns that are blank for all unresolved rows: "
            + ", ".join(f"`{col}`" for col in sorted(unavailable))
            + "."
        )
    if synthesized:
        notes.append(
            "No complete row matched the values you named, so missing features were filled with column "
            "medians/typical values."
        )
    if singular_fallback:
        notes.append("No specific row was named, so the next unresolved row was used.")
    if overrides:
        notes.append(
            "Request values: " + ", ".join(f"`{col}` = `{value}`" for col, value in overrides.items()) + "."
        )
    if re.search(r"\b(who will win|who wins|winner|champions?|league title)\b", ql) and len(rows) > 1:
        notes.append(
            "This predicts individual rows; an overall winner or champion needs a full standings simulation."
        )
    return QAAnswer(
        question=question,
        answer=answer,
        kind="prediction",
        table=_records(table_frame),
        rows_matched=len(rows),
        note=" ".join(notes) or None,
    )


# ---------------------------------------------------------------------------
# The rule engine
# ---------------------------------------------------------------------------

def _rules_answer(
    data: pd.DataFrame,
    profile: DatasetProfile,
    question: str,
    variants: list[tuple[str, str]],
    info: dict[str, Any] | None,
    modeling: ModelingResult | None,
) -> QAAnswer | None:
    q = question.strip()
    ql = q.lower()
    columns = set(map(str, data.columns))
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & columns
    # Short measure aliases ("price" -> unitPrice, "goals" -> homeGoals/awayGoals)
    # so ordinary questions can name numeric columns without exact headers.
    base_variants = variants
    # Words that appear in category values stay available as filter values, not aliases.
    value_words: set[str] = set()
    for col_profile in profile.columns:
        if col_profile.role in ("numeric", "datetime", "text", "id") or col_profile.name not in data.columns:
            continue
        series = data[col_profile.name].dropna().astype(str).str.strip()
        if series.nunique() > 150:
            continue
        for value in series.unique():
            value_words.update(word for word in _norm(value).split() if len(word) >= 3)
    aliases = _measure_aliases(sorted(columns), numeric_cols, value_words)
    flag_aliases = _flag_aliases(sorted(columns), data, profile, value_words)
    variants = list(base_variants) + list(aliases) + flag_aliases

    # 0. "show rows with missing X" listings (before the general quality summary)
    missing_listing = _missing_rows_answer(q, data, profile, variants)
    if missing_listing is not None:
        return missing_listing

    # 1. Data quality / structure questions
    if _m(ql, r"\b(missing|nulls?|null|empty|blank|nan|duplicat\w*|quality|dirty|wrong|issues?|problems?)\b"):
        return _quality_answer(q, profile)

    # 2. Schema: what columns exist?
    if _m(ql, r"\b(describe|schema|structure)\b") or (
        _m(ql, r"\b(what|which|list|show)\b.*\b(columns?|fields?|variables?|features?)\b")
        and not _m(ql, r"\bhow many\b")
    ):
        return _schema_answer(q, profile)

    # 2a. Meta questions: target, summary, date range
    if _m(ql, r"\b(what|which)\b.*\b(target|outcome|label)\b.*\b(predict|predicted|predicting|model|models|column)\b") or _m(
        ql, r"\bwhat is the target\b|\bwhat's the target\b|\bwhich column is (?:the )?target\b"
    ):
        return _target_answer(q, info, modeling)
    if _m(ql, r"\b(summar\w+|overview|what is this dataset about|what's this dataset about|what is the data about|dataset description)\b"):
        return _summary_answer(q, profile, info, modeling)
    if _m(ql, r"\b(date range|date span|time range|time span|period covered|earliest and latest|start and end date|first and last date)\b"):
        date_answer = _date_range_answer(q, data, base_variants)
        if date_answer is not None:
            return date_answer

    # 2a-bis. Prediction requests ("predict result for A vs B", "what if pHome is 0.5 ...").
    prediction = _prediction_answer(
        q, data, profile, info, modeling, base_variants, variants, numeric_cols, aliases
    )
    if prediction is not None:
        return prediction

    # Grouped question? Computed once and reused by the checks below.
    group_col = _detect_group_column(q, variants, profile, info, columns)

    # 2b. Row listings: "top 10 customers by monthly_charges where ...", "sorted by ...".
    # "top 5 home teams by home goals" names a group column before "by", so it is a
    # grouped comparison (handled in step 6), not a row listing.
    listing = _parse_listing(q, variants, numeric_cols)
    if listing is not None and group_col is not None and _m(ql, r"\b(top|bottom)\s+\d+\b"):
        listing = None
    if listing is not None:
        _sort_col, _asc, _n, cleaned = listing
        listing_conditions: list[Condition] | None = None
        clause = _FILTER_CLAUSE_RE.search(cleaned)
        if clause:
            parsed = _parse_conditions(clause.group(1), data, variants)
            if not parsed:
                return None
            listing_conditions = parsed
        return _listing_answer(q, data, listing_conditions, listing)

    # 2b-bis. Future/unresolved rows ("show future fixtures").
    future_listing = _future_rows_answer(q, data, profile, info, variants, numeric_cols)
    if future_listing is not None:
        return future_listing

    # 2c. Distribution / histogram of a numeric column ("plot the distribution of X"),
    #     optionally split by a group ("histogram of X by league") or restricted to
    #     matching values ("histogram of X for la-liga").
    pie_numeric = (
        _wants_pie(q)
        and not _m(ql, r"\b(average|avg|mean|median|sum|total|by|per|each|rate|percentage|share)\b")
        and _find_column(q, variants, allowed=numeric_cols) is not None
    )
    if _m(ql, r"\b(distribution|histogram|hist|spread|density)\b") or pie_numeric:
        col = _find_column(q, variants, allowed=numeric_cols)
        if col is None and info is not None and info["task"] == "regression" and info["name"] in numeric_cols:
            col = info["name"]
        if col is not None:
            series = pd.to_numeric(data[col], errors="coerce")
            if group_col is not None and group_col != col and group_col in data.columns:
                work = pd.DataFrame({col: series, group_col: data[group_col]}).dropna()
                if len(work):
                    stats = (
                        work.groupby(group_col)[col]
                        .agg(rows="size", mean="mean", median="median", std="std", min="min", max="max")
                        .reset_index()
                    )
                    total_groups = len(stats)
                    stats = stats.sort_values("rows", ascending=False).head(15)
                    stats["rows"] = stats["rows"].astype(int)
                    for stat_col in stats.columns:
                        if pd.api.types.is_float_dtype(stats[stat_col]):
                            stats[stat_col] = stats[stat_col].round(3)
                    top_row = stats.sort_values("mean", ascending=False).iloc[0]
                    text = (
                        f"Distribution of `{col}` by `{group_col}` across {len(work):,} non-missing rows. "
                        f"Highest mean: **{top_row[group_col]}** with **{_num(top_row['mean'])}** "
                        f"(median {_num(top_row['median'])} from {int(top_row['rows']):,} rows)."
                    )
                    return QAAnswer(
                        question=q,
                        answer=text,
                        kind="group",
                        table=_records(stats),
                        rows_matched=len(work),
                        note=_group_note(len(stats), total_groups, None),
                    )
            else:
                filters = _value_matches(q, data, profile, base_variants, numeric_cols)
                mask: pd.Series | None = None
                cond_text = ""
                if filters:
                    mask, cond_text = _value_condition_mask(data, filters)
                values = (series[mask] if mask is not None else series).dropna().astype(float)
                if len(values):
                    scope = f" where {cond_text}" if cond_text else ""
                    text = (
                        f"Distribution of `{col}` across {len(values):,} non-missing rows{scope}: "
                        f"mean {_num(values.mean())}, median {_num(values.median())}, "
                        f"min {_num(values.min())}, max {_num(values.max())}."
                    )
                    if cond_text:
                        text += f" ({int(mask.sum()):,} rows match, out of {len(data):,} total.)" if mask is not None else ""
                    if pie_numeric:
                        text += " A pie chart needs categorical values, so this shows the distribution instead."
                    note = f"Filter applied: {cond_text}." if cond_text else None
                    return QAAnswer(
                        question=q,
                        answer=text,
                        kind="filter" if cond_text else "stat",
                        rows_matched=len(values),
                        note=note,
                    )
                if cond_text:
                    return QAAnswer(
                        question=q,
                        answer=f"No rows where {cond_text} have numeric `{col}` values.",
                        kind="filter",
                        rows_matched=0,
                        note=f"Filter applied: {cond_text}.",
                    )

    # 3. Overall target distribution (optionally filtered by implicit category values)
    if info is not None and info["name"] in columns:
        mentions_target = _find_column(q, variants, allowed={info["name"]}) is not None
        clause_present = _FILTER_CLAUSE_RE.search(q) is not None
        rate_words = _m(ql, _RATE_WORDS)
        agg_words = _m(ql, r"\b(average|avg|mean|median|sum|std|min|max|minimum|maximum)\b")
        dist_words = _m(
            ql,
            r"\b(distribut\w*|breakdown|split|balance|imbalanced?|percent\w*|share|proportion|"
            r"how many|count|value counts?|overall)\b",
        )
        chart_subject = _m(
            ql,
            r"\b(distribut\w*|breakdown|pie(?:\s+chart)?|bar(?:\s+chart)?|barplot|countplot|chart|plot)\s+"
            r"(?:of|for|showing|show)\b|\bdistribution\b",
        )
        # An overall distribution must not silently ignore a category value in the
        # question ("what percentage of Two year customers churn?"); class values
        # of the target itself ("what percentage of species is setosa?") are fine.
        value_filters = (
            [
                (phrase, cols)
                for phrase, cols in _value_matches(q, data, profile, base_variants, numeric_cols)
                if any(col != info["name"] for col in cols)
            ]
            if mentions_target and not clause_present
            else []
        )
        target_dist_intent = rate_words or ((dist_words or chart_subject) and not agg_words)
        if mentions_target and not clause_present and group_col is None and target_dist_intent and not agg_words:
            if value_filters:
                # Rate questions on a filtered subset ("churn rate in Month-to-month",
                # "what percentage of Plus customers renewed?") are handled by the
                # implicit-value rate logic (single class share, or a breakdown for
                # multi-class targets). Distribution/chart wording gets the breakdown.
                if not rate_words:
                    filtered_dist = _filtered_target_distribution_answer(q, data, info, value_filters)
                    if filtered_dist is not None:
                        return filtered_dist
            else:
                return _distribution_answer(q, data, info)

    # 4. Drivers / feature importance
    if _m(
        ql,
        r"\b(drives?|driving|influenc\w*|important|importance|factors?|key|significant|"
        r"what (?:causes|determines|predicts|affects|explains|matters))\b|feature importance",
    ):
        return _drivers_answer(q, modeling)

    # 5. Filters: "... where <column> <op> <value> ..."
    main = q
    conditions: list[Condition] | None = None
    clause_match = _FILTER_CLAUSE_RE.search(q)
    if clause_match:
        parsed = _parse_conditions(clause_match.group(1), data, variants)
        if parsed:
            conditions = parsed
            main = q[: clause_match.start()]
    if conditions:
        # "average monthly_charges in la-liga where churn = Yes" -> add the
        # value mentioned outside the filter clause.
        implicit = _value_matches(main, data, profile, base_variants, numeric_cols)
        if implicit:
            phrase, value_cols = implicit[0]
            used_cols = {cond.column for cond in conditions}
            for col in value_cols:
                if col in used_cols:
                    continue
                actual = _actual_category_value(data, col, phrase)
                conditions.append(Condition(col, "=", actual))
                used_cols.add(col)
        filtered = _filter_answer(
            q, data, profile, conditions, main, info, base_variants, aliases=aliases
        )
        if filtered is not None:
            return filtered

    # 5a. Boolean-flag shares/listings ("what percentage were correct?", "show incorrect rows",
    #     "modelPick accuracy") before implicit target-class handling.
    flag_answer = _flag_metric_answer(q, data, profile, variants, group_col, info)
    if flag_answer is not None:
        return flag_answer

    # 5b. Aggregate / count / list / rate filtered by category values mentioned without "where":
    #     "How many home goals does la-liga have?", "how many matches did Real Madrid play?"
    implicit_answer = _implicit_value_answer(
        q, data, profile, base_variants, numeric_cols, aliases=aliases, group_col=group_col, info=info
    )
    if implicit_answer is not None:
        return implicit_answer

    # 6. Grouped questions ("... by <column>")
    if group_col is not None:
        grouped = _grouped_answer(q, data, profile, group_col, info, variants)
        if grouped is not None:
            return grouped

    # 6b. Direct comparison of two numeric columns ("compare home and away goals")
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & columns
    if _m(ql, r"\b(compare|comparison|versus|vs\.?|against|difference between)\b"):
        # Merge full-name matches with shared-alias matches: "compare home and away
        # goals" finds "away goals" directly, and the "goals" alias adds "homeGoals".
        comp_measures: list[str] = []
        for col in _find_columns_in_order(q, base_variants, allowed=numeric_cols) + _find_columns_in_order(
            q, list(aliases), allowed=numeric_cols
        ):
            if col not in comp_measures:
                comp_measures.append(col)
        if len(comp_measures) >= 2:
            compared = _compare_measures_answer(q, data, comp_measures)
            if compared is not None:
                return compared

    # 7. Overall statistics on numeric columns (several columns named by one alias such
    #    as "goals" are summed row-wise, e.g. "average number of goals per match").
    agg = _detect_agg(ql)
    if agg in _STAT_AGGS:
        measures = [
            col for col in _measure_columns(q, numeric_cols, base_variants, aliases) if col in numeric_cols
        ]
        if not measures and info is not None and info["task"] == "regression" and info["name"] in numeric_cols:
            # Only fall back to the target for overall statistics; when the question
            # names a category value ("total revenue for north") an unfiltered
            # overall number would be misleading.
            has_value_filter = any(
                any(name != info["name"] for name in cols)
                for _, cols in _value_matches(q, data, profile, base_variants, numeric_cols)
            )
            if not has_value_filter:
                measures = [info["name"]]
        # "which match has the highest pHome?" asks for the single row, not the max value.
        if (
            measures
            and _m(ql, r"\b(?:which|what)\s+(?!(?:is|are|was|were|does|do|did|will|would|can|could|should)\b)")
            and _m(
                ql,
                r"\b(?:has|had|have|contains?|shows?|recorded)\b.*\b"
                r"(?:highest|largest|max(?:imum)?|most|greatest|lowest|smallest|min(?:imum)?|least|fewest)\b",
            )
            and not _m(ql, r"\b(average|avg|mean|median|rate|rates|percentage|percent|share|proportion|count|counts|number of|per|each)\b")
        ):
            ascending = bool(_m(ql, r"\b(lowest|smallest|min(?:imum)?|least|fewest)\b"))
            extreme = _extreme_row_answer(q, data, measures, ascending)
            if extreme is not None:
                return extreme
        if len(measures) >= 2:
            combined_answer = _combined_measure_answer(q, data, measures, agg)
            if combined_answer is not None:
                return combined_answer
        if len(measures) == 1:
            return _stat_answer(q, data, measures[0], agg)

    # 8. "How many ..." / counts
    if _m(ql, r"\b(how many|number of|count of|count the)\b"):
        if _m(ql, r"\b(columns?|fields?|variables?|features?)\b"):
            return QAAnswer(
                question=q,
                answer=f"The dataset has **{len(data):,}** rows and **{len(data.columns)}** columns.",
                kind="overview",
            )
        col = _find_column(q, variants)
        if col is not None:
            flag_answer = _boolean_flag_answer(q, data, col, ql)
            if flag_answer is not None:
                return flag_answer
            non_null = int(data[col].notna().sum())
            distinct = int(data[col].nunique(dropna=True))
            if _m(ql, r"\b(unique|distinct|different)\b"):
                text = (
                    f"`{col}` has **{distinct:,}** distinct values (out of {non_null:,} non-missing rows "
                    f"in a {len(data):,}-row dataset)."
                )
            else:
                text = (
                    f"`{col}` has **{non_null:,}** non-missing values across **{distinct:,}** distinct values "
                    f"(out of {len(data):,} rows)."
                )
            return QAAnswer(question=q, answer=text, kind="overview")
        entity_answer = _distinct_entity_answer(q, data, profile)
        if entity_answer is not None:
            return entity_answer
        return QAAnswer(
            question=q,
            answer=f"The dataset has **{len(data):,}** rows and {len(data.columns)} columns.",
            kind="overview",
        )

    # 9. Correlation between two numeric columns
    if _m(ql, r"\b(correlat\w*|relationship|related|association)\b"):
        mentioned = _find_columns_in_order(q, variants, allowed=numeric_cols)
        if (
            len(mentioned) == 1
            and info is not None
            and info["task"] == "regression"
            and info["name"] in numeric_cols
            and info["name"] not in mentioned
        ):
            mentioned.append(info["name"])
        if len(mentioned) >= 2:
            left, right = mentioned[0], mentioned[1]
            pair = pd.DataFrame(
                {
                    "x": pd.to_numeric(data[left], errors="coerce"),
                    "y": pd.to_numeric(data[right], errors="coerce"),
                }
            ).dropna()
            if len(pair) >= 3 and float(pair["x"].std()) > 0 and float(pair["y"].std()) > 0:
                r = float(pair["x"].corr(pair["y"]))
                strength = "weak" if abs(r) < 0.3 else ("moderate" if abs(r) < 0.7 else "strong")
                direction_word = "positive" if r > 0 else "negative"
                text = (
                    f"The Pearson correlation between `{left}` and `{right}` is **{r:.3f}** "
                    f"across {len(pair):,} rows ({strength} {direction_word} linear relationship)."
                )
                return QAAnswer(question=q, answer=text, kind="stat", rows_matched=len(pair))
        return QAAnswer(
            question=q,
            answer="Correlation needs two numeric columns — name them explicitly, e.g. "
            "\"correlation between <column A> and <column B>\".",
            kind=_HELP_KIND,
        )

    # 10. Value counts / most or least common values of a column
    least_common = bool(_m(ql, r"\b(least common|least frequent|rarest|uncommon(?:est)?|infrequent)\b"))
    if least_common or _m(ql, r"\b(most common|frequent|value counts?|top values?|unique values?)\b"):
        col = _find_column(q, variants)
        if col is not None:
            return _counts_answer(q, data, col, least=least_common)

    # 10. A bare column name: "what is churn?" / "tell me about monthly_charges"
    col = _find_column(q, variants)
    if col is not None and _m(ql, r"\b(what is|what's|tell me about|describe|info|details)\b"):
        col_profile = profile.column(col)
        if col_profile is not None:
            if info is not None and col == info["name"]:
                return _distribution_answer(q, data, info)
            if col_profile.role == "numeric" and col_profile.stats:
                stats = col_profile.stats
                text = (
                    f"`{col}` is numeric: mean {_num(stats.get('mean'))}, median {_num(stats.get('median'))}, "
                    f"min {_num(stats.get('min'))}, max {_num(stats.get('max'))} "
                    f"({col_profile.missing_pct:.1f}% missing, {col_profile.unique_count:,} distinct values)."
                )
                return QAAnswer(question=q, answer=text, kind="stat")
            if col_profile.top_values:
                parts = ", ".join(f"`{t['value']}` {t['pct']}%" for t in col_profile.top_values[:5])
                text = (
                    f"`{col}` is categorical with {col_profile.unique_count:,} distinct values "
                    f"({col_profile.missing_pct:.1f}% missing). Top values: {parts}."
                )
                return QAAnswer(
                    question=q,
                    answer=text,
                    kind="stat",
                    table=[
                        {"value": t["value"], "rows": t["count"], "share (%)": t["pct"]}
                        for t in col_profile.top_values
                    ],
                )

    return None


# ---------------------------------------------------------------------------
# Help text (offline fallback)
# ---------------------------------------------------------------------------

def _help_text(profile: DatasetProfile, target: str | None = None, *, llm_available: bool = False) -> str:
    numeric = [c.name for c in profile.columns if c.role == "numeric"][:2]
    categorical = [c.name for c in profile.columns if c.role == "categorical"][:2]
    num = numeric[0] if numeric else "<numeric column>"
    cat = categorical[0] if categorical else "<categorical column>"
    cat_profile = profile.column(cat)
    example_value = cat_profile.top_values[0]["value"] if cat_profile and cat_profile.top_values else "<value>"
    tgt = target or "<target>"
    lines = [
        "I couldn't map that question to something I can generate offline. "
        "Here are the kinds of requests I can handle from this dataset:",
        "",
        f"- **Overall:** \"How many rows?\", \"What is the average `{num}`?\", "
        f"\"What percentage of `{tgt}` is <class>?\"",
        f"- **Filters:** \"How many rows where `{cat}` = {example_value}?\", "
        f"\"What is the average `{num}` where `{cat}` = {example_value} and `{num}` > 10?\"",
        f"- **Groups:** \"Top 5 `{cat}` by average `{num}`\", \"What is the `{tgt}` rate by `{cat}`?\", "
        f"\"How many rows for each `{cat}`?\"",
        f"- **Charts:** \"Plot the `{tgt}` rate by `{cat}`\", \"Plot the distribution of `{num}`\"",
        f"- **Row lists:** \"Show the top 5 rows by `{num}`\", \"List rows where `{cat}` = {example_value} sorted by `{num}`\"",
        f"- **Drivers:** \"What drives `{tgt}`?\"",
        "- **Data quality:** \"Which columns have missing values?\", \"Are there duplicate rows?\"",
        "",
    ]
    if llm_available:
        lines.append(
            "For anything else, rephrase with the exact column names from the **Data profile** tab — "
            "the configured LLM will try to write and run the analysis code for it."
        )
    else:
        lines.append(
            "For free-form requests (custom charts, new columns, predictions for a specific row, etc.), "
            "connect an LLM: set `DATAPILOT_LLM_API_KEY` and `DATAPILOT_LLM_MODEL` (plus "
            "`DATAPILOT_LLM_BASE_URL` for providers like OpenRouter) and restart the app."
        )
    lines.append("Tip: use the exact column names shown in the **Data profile** tab.")
    return "\n".join(lines)


def _help_answer(
    question: str,
    profile: DatasetProfile,
    target: str | None = None,
    *,
    llm_available: bool = False,
) -> QAAnswer:
    return QAAnswer(
        question=question,
        answer=_help_text(profile, target, llm_available=llm_available),
        kind=_HELP_KIND,
    )


def _generative_answer(
    data: pd.DataFrame,
    profile: DatasetProfile,
    question: str,
    *,
    modeling: ModelingResult | None,
    target: str | None,
    llm: LLMConfig,
    history: list[Any] | None,
    hint_text: str | None = None,
) -> QAAnswer | None:
    """Lazily call the generative layer (imported here to avoid a circular import)."""
    from .generative import generated_answer

    return generated_answer(
        data,
        profile,
        question,
        modeling=modeling,
        target=target,
        llm=llm,
        history=history,
        hint_text=hint_text,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ask(
    df: pd.DataFrame,
    profile: DatasetProfile,
    question: str,
    *,
    modeling: ModelingResult | None = None,
    target: str | None = None,
    llm: LLMConfig | None = None,
    prefer_llm: bool = False,
    use_llm: bool = False,
    history: list[Any] | None = None,
) -> QAAnswer:
    """Answer (or generate) a response to a natural-language request about ``df``.

    Parameters
    ----------
    modeling, target:
        Optional modelling result / target column from the analysis run, used
        for target questions, feature-importance questions and predictions
        from the fitted model.
    llm:
        Explicit LLM configuration. When omitted and ``use_llm`` is true the
        environment is checked (``llm_config_from_env``).
    prefer_llm:
        When an LLM is available, generate every answer through the LLM (the
        rule engine's result, if any, is passed along as context).
    history:
        Earlier :class:`QAAnswer` items, passed to the generative layer so
        follow-up requests ("now filter to ...") have context.
    """
    q = (question or "").strip()
    data = normalize_columns(df)
    if not q:
        return _help_answer(q, profile, target)
    variants = _column_variants([str(c) for c in data.columns])
    info = _target_info(data, profile, modeling, target)
    if use_llm and llm is None:
        llm = llm_config_from_env()

    rules: QAAnswer | None = None
    rules_error: str | None = None
    try:
        rules = _rules_answer(data, profile, q, variants, info, modeling)
    except Exception as exc:  # noqa: BLE001 - never let Q&A crash the app
        rules_error = str(exc)[:160]

    rules_ok = rules is not None and rules.kind != _HELP_KIND
    if rules_ok and _wants_chart(q):
        assert rules is not None
        charts = _rule_charts(data, profile, q, rules, info)
        if charts:
            chart_note = "Chart generated locally from the data (offline, no LLM used)."
            if rules.note and "chart generated locally" in rules.note.lower():
                note = rules.note if "offline" in rules.note.lower() else f"{rules.note} (offline, no LLM used)."
            else:
                note = f"{rules.note} {chart_note}" if rules.note else chart_note
            rules = replace(rules, charts=charts, note=note)

    # 1. The user prefers generated answers for every question.
    if prefer_llm and llm is not None:
        hint_text = None
        if rules_ok and rules is not None:
            hint_text = f"Rule-engine result: {rules.answer}"
            if rules.table:
                hint_text += (
                    "\nRule-engine table: "
                    + json.dumps(rules.table[:15], ensure_ascii=False, default=str)
                )
        generated = _generative_answer(
            data, profile, q, modeling=modeling, target=target, llm=llm, history=history, hint_text=hint_text
        )
        if generated is not None:
            if generated.kind != _HELP_KIND or not rules_ok or rules is None:
                return generated
            # The LLM failed on a question the rules can answer: fall back gracefully.
            reason = generated.note or "The LLM call did not succeed."
            return replace(rules, note=f"{reason} Showing the rule-based answer instead.")

    # 2. Recognised question: answer instantly with the rule engine (plus a chart if asked).
    if rules_ok and rules is not None:
        # Predictions can use the LLM's fitted-model code when the user has an LLM
        # configured; if generation fails, the offline prediction is returned.
        if rules.kind == "prediction" and llm is not None:
            generated = _generative_answer(
                data, profile, q, modeling=modeling, target=target, llm=llm, history=history
            )
            if generated is not None and generated.kind != _HELP_KIND:
                return generated
        return rules

    # 3. Unrecognised question: let the LLM write and run analysis code when configured.
    if llm is not None:
        generated = _generative_answer(
            data, profile, q, modeling=modeling, target=target, llm=llm, history=history
        )
        if generated is not None:
            if rules_error and generated.kind == _HELP_KIND and not generated.note:
                generated.note = f"Something went wrong while computing that: {rules_error}"
            return generated

    # 4. No LLM: explain what is supported.
    help_answer = _help_answer(q, profile, target, llm_available=False)
    if rules_error:
        help_answer.note = f"Something went wrong while computing that: {rules_error}"
    return help_answer


def example_questions(profile: DatasetProfile, task: TaskSpec | None = None) -> list[str]:
    """A few requests tailored to the current dataset, for the UI's suggestion buttons."""
    target = task.target if task is not None and getattr(task, "target", None) else None
    target_profile = profile.column(target) if target else None
    categoricals = [c for c in profile.columns if c.role == "categorical" and c.name != target]
    numerics = [c for c in profile.columns if c.role == "numeric" and c.name != target]
    examples: list[str] = []

    # Prefer a low-cardinality categorical column to group by (a date or ID-like
    # column with dozens/hundreds of distinct values makes unreadable groups).
    group_cats = sorted(
        categoricals,
        key=lambda c: (
            0 if 3 <= c.unique_count <= 12 else 1 if c.unique_count == 2 else 2,
            c.unique_count,
            c.missing_pct,
        ),
    )
    cat = group_cats[0] if group_cats else None

    if cat is not None and numerics:
        if target_profile is not None and target_profile.role == "categorical":
            examples.append(f"Plot {target} rate by {cat.name}")
        else:
            examples.append(f"Plot average {numerics[0].name} by {cat.name}")
    elif numerics:
        examples.append(f"Plot the distribution of {numerics[0].name}")

    if numerics:
        examples.append(f"Show the top 5 rows by {numerics[0].name}")

    if target and target_profile is not None and target_profile.role == "categorical":
        examples.append(f"What drives {target}?")

    if cat is not None and numerics:
        examples.append(f"Top 5 {cat.name} by average {numerics[0].name}")

    if cat is not None and cat.top_values:
        examples.append(f"Show rows where {cat.name} = {cat.top_values[0]['value']}")

    if target_profile is not None and target_profile.role == "categorical" and target_profile.top_values:
        classes = sorted(t["value"] for t in target_profile.top_values)
        examples.append(f"Show rows where {target} = {classes[-1]}")

    if len(examples) < 4 and numerics:
        examples.append(f"What is the average {numerics[0].name}?")

    if len(examples) < 4:
        examples.append("Which columns have missing values?")

    unique: list[str] = []
    for example in examples:
        if example not in unique:
            unique.append(example)
    return unique[:4]
