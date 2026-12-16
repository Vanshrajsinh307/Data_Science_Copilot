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
    r"distribution|distributions|scatter|barplot|bar plot|pie chart|line chart|heatmap|draw)\b"
)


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
    r"\b(plot|plots|chart|charts|graph|graphs|histogram|hist|visuali[sz]e)\b"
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
            if f" {phrase} " in padded:
                cols = groups.setdefault(phrase, [])
                if col not in cols:
                    cols.append(col)
    ordered = sorted(groups.items(), key=lambda item: len(item[0]), reverse=True)
    picked: list[tuple[str, list[str]]] = []
    for phrase, cols in ordered:
        if any(f" {phrase} " in f" {longer} " for longer, _ in picked):
            continue
        picked.append((phrase, cols))
    return picked


def _value_matches(
    question: str,
    data: pd.DataFrame,
    profile: DatasetProfile,
    variants: list[tuple[str, str]],
    exclude_columns: set[str],
) -> list[tuple[str, list[str]]]:
    """Value mentions in a question, ignoring column-name phrases (e.g. "home goals").

    A word is kept when it is itself a category value: if a ``home`` column exists
    and another column contains the value "home", "how many home matches ..."
    still filters on that value.
    """
    padded = _norm(question)
    present = {phrase for phrase, _ in _find_value_matches(padded, data, profile)}
    for variant, col in variants:
        if col not in exclude_columns or variant in present:
            continue
        padded = padded.replace(f" {variant} ", " ")
    padded = " " + re.sub(r"\s+", " ", padded).strip() + " "
    return _find_value_matches(padded, data, profile)


def _actual_category_value(data: pd.DataFrame, col: str, phrase: str) -> str:
    for value in data[col].dropna().astype(str).str.strip().unique():
        if _norm(value).strip() == phrase:
            return str(value)
    return phrase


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
    matches = _value_matches(question, data, profile, variants, set(numeric_cols))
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
        # ("what share of X are <class>?"); other values are filters.
        class_phrase: str | None = None
        filter_matches: list[tuple[str, list[str]]] = []
        for phrase, cols in matches:
            non_target = [col for col in cols if col != target_name]
            if non_target:
                filter_matches.append((phrase, non_target))
            elif class_phrase is None:
                class_phrase = phrase
        if not filter_matches:
            return None
        mask, cond_text = _value_condition_mask(data, filter_matches)
        if mask is None:
            return None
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
        note = f"Filter applied: {cond_text}."
        if matched > 10:
            note += " Table shows the first 10 matching rows."
        if positive is not None:
            hit = int((series == positive).sum())
            valid = int(len(series))
            rate = round(100.0 * hit / valid, 1) if valid else 0.0
            text = (
                f"Among the **{matched:,}** matching rows (out of {total:,}), **{rate}%** have "
                f"`{target_name}` = `{positive}` ({hit:,} of {valid:,} rows)."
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
            rows_matched=matched,
            note=note,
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
    rate_intent = _m(ql, _RATE_WORDS)
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & set(map(str, data.columns))
    categorical_cols = {c.name for c in profile.columns if c.role == "categorical"}
    metric_col = _find_column(ql, variants, allowed=numeric_cols) if agg is not None else None
    if metric_col is None and agg is None:
        mentioned_numeric = _find_column(ql, variants, allowed=numeric_cols)
        if mentioned_numeric is not None and mentioned_numeric != group_col:
            metric_col = mentioned_numeric
            # "which league has the most homeGoals?" asks for a total, while a
            # bare "... highest homeGoals by league" defaults to the average.
            agg = "sum" if _m(ql, r"\bmost\b") and not _m(ql, r"\b(highest|top|average|avg|mean)\b") else "mean"
    target_name = info["name"] if info else None
    target_is_categorical = info is not None and info["task"] == "classification" and target_name != group_col
    target_is_numeric = info is not None and info["task"] == "regression" and target_name != group_col
    if metric_col is None and agg is not None and target_is_numeric:
        metric_col = target_name  # type: ignore[assignment]
    if metric_col is None and target_is_numeric and agg is None and not rate_intent:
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

    if (
        target_is_categorical
        and info is not None
        and target_name is not None
        and target_name in data.columns
        and (rate_intent or mentions_target or agg is None)  # bare "churn by contract_type" -> distribution
        and not (agg in _STAT_AGGS and metric_col is not None and not rate_intent)
        and not (mentions_target is False and rate_intent is False and _find_column(ql, variants, allowed=categorical_cols) is not None)
    ):
        series = sub[target_name].astype(str)
        classes = [str(c) for c in (info["classes"] or sorted(series.dropna().unique().tolist()))]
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
        values = pd.to_numeric(sub[metric_col], errors="coerce")
        pairs = pd.DataFrame({"group": sub[group_col].values, "value": values.values}).dropna()
        if pairs.empty:
            return QAAnswer(
                question=question,
                answer=f"`{metric_col}` has no numeric values to aggregate.",
                kind="group",
            )
        stats = pairs.groupby("group")["value"].agg(agg).rename(f"{agg} {metric_col}")
        result = pd.concat([rows_count, stats], axis=1)
        sort_col = f"{agg} {metric_col}"
        shown = _sorted_head(result, sort_col, asc, n_requested)
        top_group = str(shown.index[0])
        top_row = shown.iloc[0]
        narrative = (
            f"{_AGG_LABELS[agg]} `{metric_col}` by `{group_col}`. "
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


def _counts_answer(question: str, data: pd.DataFrame, col: str) -> QAAnswer:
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
    top_value = str(counts.index[0]) if len(counts) else "n/a"
    top_count = int(counts.iloc[0]) if len(counts) else 0
    text = (
        f"`{col}` has **{len(counts):,}** distinct values across {total:,} non-missing rows. "
        f"Most common: **{top_value}** ({top_count:,} rows, {100.0 * top_count / total:.1f}%)."
    )
    return QAAnswer(question=question, answer=text, kind="stat", table=_records(table), rows_matched=total)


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
    charts: list[bytes] = []
    try:
        if answer.table and answer.kind in ("group", "target", "stat"):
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
                        charts.append(
                            _bar_chart_png(
                                [label for label, _ in pairs],
                                [value for _, value in pairs],
                                title=f"{value_label} by {label_col}",
                                value_label=value_label,
                            )
                        )
                        return charts
        if _m(ql, r"\b(distribution|histogram|hist|spread)\b"):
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
                values = pd.to_numeric(data[col], errors="coerce").dropna().astype(float)
                if len(values):
                    charts.append(_hist_chart_png(values, col))
    except Exception:
        return charts
    return charts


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

    # 1. Data quality / structure questions
    if _m(ql, r"\b(missing|nulls?|null|empty|blank|nan|duplicat\w*|quality|dirty|wrong|issues?|problems?)\b"):
        return _quality_answer(q, profile)

    # 2. Schema: what columns exist?
    if _m(ql, r"\b(describe|schema|structure)\b") or (
        _m(ql, r"\b(what|which|list|show)\b.*\b(columns?|fields?|variables?|features?)\b")
        and not _m(ql, r"\bhow many\b")
    ):
        return _schema_answer(q, profile)

    # 2b. Row listings: "top 10 customers by monthly_charges where ...", "sorted by ..."
    listing = _parse_listing(q, variants, numeric_cols)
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

    # 2c. Distribution / histogram of a numeric column ("plot the distribution of X")
    if _m(ql, r"\b(distribution|histogram|hist|spread|density)\b"):
        col = _find_column(q, variants, allowed=numeric_cols)
        if col is None and info is not None and info["task"] == "regression" and info["name"] in numeric_cols:
            col = info["name"]
        if col is not None:
            values = pd.to_numeric(data[col], errors="coerce").dropna().astype(float)
            if len(values):
                text = (
                    f"Distribution of `{col}` across {len(values):,} non-missing rows: "
                    f"mean {_num(values.mean())}, median {_num(values.median())}, "
                    f"min {_num(values.min())}, max {_num(values.max())}."
                )
                note = "Chart generated locally from the data." if _wants_chart(q) else None
                return QAAnswer(question=q, answer=text, kind="stat", rows_matched=len(values), note=note)

    # Grouped question? Computed once and reused by the checks below.
    group_col = _detect_group_column(q, variants, profile, info, columns)

    # 3. Overall target distribution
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
        if (
            mentions_target
            and not clause_present
            and not value_filters
            and group_col is None
            and (rate_words or (dist_words and not agg_words))
        ):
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

    # 7. Overall statistics on one numeric column
    agg = _detect_agg(ql)
    numeric_cols = {c.name for c in profile.columns if c.role == "numeric"} & columns
    if agg in _STAT_AGGS:
        col = _find_column(q, variants, allowed=numeric_cols)
        if col is None and info is not None and info["task"] == "regression" and info["name"] in numeric_cols:
            # Only fall back to the target for overall statistics; when the question
            # names a category value ("total revenue for north") an unfiltered
            # overall number would be misleading.
            has_value_filter = any(
                any(name != info["name"] for name in cols)
                for _, cols in _value_matches(q, data, profile, base_variants, numeric_cols)
            )
            if not has_value_filter:
                col = info["name"]
        if col is not None:
            return _stat_answer(q, data, col, agg)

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

    # 10. Value counts / most common values of a column
    if _m(ql, r"\b(most common|frequent|value counts?|top values?|unique values?)\b"):
        col = _find_column(q, variants)
        if col is not None:
            return _counts_answer(q, data, col)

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

    if categoricals and numerics:
        cat = categoricals[0]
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

    if categoricals and numerics:
        cat = categoricals[0]
        examples.append(f"Top 5 {cat.name} by average {numerics[0].name}")

    if categoricals and categoricals[0].top_values:
        cat = categoricals[0]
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
