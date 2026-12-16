"""Ask DataPilot: natural-language questions about a dataset.

Two layers:

1. **Rule-based engine (always available, offline).** Parses common questions —
   filters, averages/medians/ratios, group-bys and rates, value counts,
   feature importance, data-quality checks — and computes the answer directly
   with pandas. Nothing leaves the machine.
2. **Optional LLM layer.** Any question the rules cannot handle (or every
   question, when the user prefers it) is sent to an OpenAI-compatible chat
   endpoint together with a compact facts sheet (schema, statistics, model
   summary, computed answer if any, and a 5-row sample). When no LLM is
   configured, DataPilot explains what kinds of questions it can answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from .insights import LLMConfig, chat_completion, llm_config_from_env
from .modeling import ModelingResult
from .pipeline import normalize_columns
from .profiling import DatasetProfile
from .task import TaskSpec

_HELP_KIND = "help"
_QA_SYSTEM_PROMPT = (
    "You are DataPilot's question-answering assistant for one tabular dataset. "
    "Answer the user's question using ONLY the facts in the JSON provided. "
    "Rules: never invent numbers, column names or category values; quote figures as given; "
    "if the facts do not contain what is needed, say briefly what is missing or what analysis "
    "would be needed instead of guessing; if 'computed_answer' is present it was calculated "
    "directly from the data, so treat it as reliable and explain it naturally; 'sample_rows' "
    "is only a 5-row preview and must never be used to compute statistics; be concise, use "
    "short markdown."
)


@dataclass
class QAAnswer:
    question: str
    answer: str
    kind: str = "help"  # filter | group | stat | quality | schema | drivers | target | overview | help | llm
    source: str = "rules"  # "rules" | "llm"
    model: str | None = None
    table: list[dict[str, Any]] | None = None
    rows_matched: int | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    """Map normalized, singular/plural name variants onto the real column names."""
    variants: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for col in columns:
        base = re.sub(r"[^a-z0-9]+", " ", str(col).lower()).strip()
        if not base:
            continue
        candidates = {base}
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
    """All columns mentioned in ``text``, ordered by where they first appear."""
    padded = _norm(text)
    hits: list[tuple[int, int, str]] = []
    for variant, col in variants:
        if allowed is not None and col not in allowed:
            continue
        pos = padded.find(f" {variant} ")
        if pos != -1:
            hits.append((pos, -len(variant), col))
    hits.sort()
    ordered: list[str] = []
    for _, _, col in hits:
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
    stat_col = _find_column(main_l, variants, allowed=numeric_cols) if agg in _STAT_AGGS else None

    target_task = info["task"] if info else None
    positive = str(info["classes"][-1]) if info and info["task"] == "classification" and info["classes"] else None

    # Natural defaults when the question names the target but no operation:
    # "price where location = X" -> average price; "churn where contract = X" -> churn rate.
    if agg is None and not rate_intent and info is not None:
        target_mentioned = _find_column(main_l, variants, allowed={info["name"]}) is not None
        if target_mentioned and target_task == "regression":
            agg = "mean"
        elif target_mentioned and target_task == "classification":
            rate_intent = True

    lines: list[str] = []
    table_frame: pd.DataFrame | None = None
    is_preview = False

    if agg in _STAT_AGGS and stat_col is not None and not (target_task == "classification" and rate_intent):
        values = pd.to_numeric(subset[stat_col], errors="coerce").dropna()
        if len(values) == 0:
            lines.append(f"`{stat_col}` has no numeric values in the matching rows.")
        else:
            stat = float(getattr(values, agg)())
            lines.append(
                f"{_AGG_LABELS[agg]} `{stat_col}` for the **{matched:,}** matching rows "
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
    elif stat_col is not None and agg in _STAT_AGGS:
        values = pd.to_numeric(subset[stat_col], errors="coerce").dropna()
        if len(values):
            stat = float(getattr(values, agg)())
            lines.append(
                f"{_AGG_LABELS[agg]} `{stat_col}` for the **{matched:,}** matching rows "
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
    # or "which contract_type has the lowest churn rate?" still ask for a grouped comparison.
    # The target itself is excluded here so "what is the churn rate?" is not treated as a group-by.
    fallback_allowed = allowed - {target_cat} if target_cat else allowed
    for match in re.finditer(r"\b(?:which|what)\s+", question, flags=re.I):
        col = _find_column(question[match.end():], variants, allowed=fallback_allowed)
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
            agg = "mean"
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

    # 1. Data quality / structure questions
    if _m(ql, r"\b(missing|nulls?|null|empty|blank|nan|duplicat\w*|quality|dirty|wrong|issues?|problems?)\b"):
        return _quality_answer(q, profile)

    # 2. Schema: what columns exist?
    if _m(ql, r"\b(describe|schema|structure)\b") or (
        _m(ql, r"\b(what|which|list|show)\b.*\b(columns?|fields?|variables?|features?)\b")
        and not _m(ql, r"\bhow many\b")
    ):
        return _schema_answer(q, profile)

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
        if (
            mentions_target
            and not clause_present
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
        filtered = _filter_answer(q, data, profile, conditions, main, info, variants)
        if filtered is not None:
            return filtered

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
# Compact facts for the LLM
# ---------------------------------------------------------------------------

def _compact_columns(profile: DatasetProfile) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for column in profile.columns:
        item: dict[str, Any] = {
            "name": column.name,
            "role": column.role,
            "missing_pct": column.missing_pct,
            "unique": column.unique_count,
        }
        if column.stats:
            item["stats"] = {key: value for key, value in column.stats.items() if value is not None}
        if column.top_values:
            item["top_values"] = column.top_values[:5]
        if column.samples:
            item["samples"] = column.samples[:3]
        out.append(item)
    return out


def _build_facts(
    data: pd.DataFrame,
    profile: DatasetProfile,
    modeling: ModelingResult | None,
    info: dict[str, Any] | None,
    hint: QAAnswer | None,
) -> dict[str, Any]:
    facts: dict[str, Any] = {
        "dataset": {
            "rows": int(len(data)),
            "columns": _compact_columns(profile),
            "duplicate_rows": profile.duplicate_rows,
            "warnings": profile.warnings[:12],
        },
        "sample_rows": _records(data.head(5)),
    }
    if info is not None:
        facts["target"] = {
            "name": info["name"],
            "task": info["task"],
            "classes": info["classes"],
            "summary": info["summary"],
        }
    if modeling is not None:
        best = modeling.best()
        facts["modeling"] = {
            "task_type": modeling.task_type,
            "target": modeling.target,
            "metric": modeling.metric_label,
            "best_model": modeling.best_model,
            "n_train": modeling.n_train,
            "n_test": modeling.n_test,
            "best_cv_score": best.cv_mean if best else None,
            "best_test_metrics": best.test_metrics if best else {},
            "best_train_score": best.train_score if best else None,
            "top_features": best.importances[:10] if best else [],
            "all_models": [
                {
                    "name": m.name,
                    "cv_mean": m.cv_mean,
                    "test_metrics": m.test_metrics,
                    "error": m.error,
                }
                for m in modeling.models
            ],
            "notes": modeling.notes,
        }
    if hint is not None and hint.kind != _HELP_KIND:
        facts["computed_answer"] = {
            "text": hint.answer,
            "table": (hint.table or [])[:25],
            "rows_matched": hint.rows_matched,
        }
    return facts


def _help_text(profile: DatasetProfile, target: str | None = None) -> str:
    numeric = [c.name for c in profile.columns if c.role == "numeric"][:2]
    categorical = [c.name for c in profile.columns if c.role == "categorical"][:2]
    num = numeric[0] if numeric else "<numeric column>"
    cat = categorical[0] if categorical else "<categorical column>"
    cat_profile = profile.column(cat)
    example_value = cat_profile.top_values[0]["value"] if cat_profile and cat_profile.top_values else "<value>"
    tgt = target or "<target>"
    return (
        "I couldn't map that question to a calculation I can compute directly. "
        "Here are the kinds of questions I can answer from this dataset:\n\n"
        f"- **Overall:** \"How many rows?\", \"What is the average `{num}`?\", \"What percentage of `{tgt}` is <class>?\"\n"
        f"- **Filters:** \"How many rows where `{cat}` = {example_value}?\", "
        f"\"What is the average `{num}` where `{cat}` = {example_value} and `{num}` > 10?\"\n"
        f"- **Groups:** \"Top 5 `{cat}` by average `{num}`\", \"What is the `{tgt}` rate by `{cat}`?\", "
        f"\"How many rows for each `{cat}`?\"\n"
        f"- **Drivers:** \"What drives `{tgt}`?\"\n"
        "- **Data quality:** \"Which columns have missing values?\", \"Are there duplicate rows?\"\n\n"
        "Tip: use the exact column names shown in the **Data profile** tab."
    )


def _help_answer(question: str, profile: DatasetProfile, target: str | None = None) -> QAAnswer:
    return QAAnswer(question=question, answer=_help_text(profile, target), kind=_HELP_KIND)


def _llm_answer(
    data: pd.DataFrame,
    profile: DatasetProfile,
    modeling: ModelingResult | None,
    info: dict[str, Any] | None,
    llm: LLMConfig,
    question: str,
    hint: QAAnswer | None,
    target: str | None,
) -> QAAnswer:
    facts = _build_facts(data, profile, modeling, info, hint)
    user = (
        "Question: " + question + "\n\nDataset facts (JSON):\n"
        + json.dumps(facts, ensure_ascii=False, default=str)
    )
    try:
        reply = chat_completion(llm, _QA_SYSTEM_PROMPT, user, timeout=max(llm.timeout, 60.0))
    except Exception as exc:  # noqa: BLE001 - fall back gracefully
        reason = (str(exc) or exc.__class__.__name__)[:160]
        if hint is not None and hint.kind != _HELP_KIND:
            fallback = QAAnswer(**hint.to_dict())
            fallback.note = f"The LLM call failed ({reason}), so this is the rule-based answer."
            return fallback
        return QAAnswer(
            question=question,
            answer=_help_text(profile, target),
            kind=_HELP_KIND,
            note=f"The LLM call failed ({reason}).",
        )
    text = (reply or "").strip()
    if not text:
        if hint is not None and hint.kind != _HELP_KIND:
            fallback = QAAnswer(**hint.to_dict())
            fallback.note = "The LLM returned an empty answer, so this is the rule-based answer."
            return fallback
        return QAAnswer(
            question=question,
            answer=_help_text(profile, target),
            kind=_HELP_KIND,
            note="The LLM returned an empty answer.",
        )
    return QAAnswer(
        question=question,
        answer=text,
        kind="llm",
        source="llm",
        model=llm.model,
        table=(hint.table if hint is not None and hint.kind != _HELP_KIND else None),
        rows_matched=(hint.rows_matched if hint is not None and hint.kind != _HELP_KIND else None),
        note=f"Grounding: computed facts for this dataset + 5 sample rows. The computed answer shown below (if any) was produced by the rule engine.",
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
) -> QAAnswer:
    """Answer a natural-language question about ``df``.

    Parameters
    ----------
    modeling, target:
        Optional modelling result / target column from the analysis run, used
        for target questions and feature-importance questions.
    llm:
        Explicit LLM configuration. When omitted and ``use_llm`` is true the
        environment is checked (``llm_config_from_env``).
    prefer_llm:
        When an LLM is available, send every question to it (the rule engine's
        result, if any, is provided as a computed hint).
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

    if prefer_llm and llm is not None:
        hint = rules if rules is not None and rules.kind != _HELP_KIND else None
        return _llm_answer(data, profile, modeling, info, llm, q, hint, target)

    if rules is not None and rules.kind != _HELP_KIND:
        return rules

    if llm is not None:
        return _llm_answer(data, profile, modeling, info, llm, q, None, target)

    help_answer = _help_answer(q, profile, target)
    if rules_error:
        help_answer.note = f"Something went wrong while computing that: {rules_error}"
    return help_answer


def example_questions(profile: DatasetProfile, task: TaskSpec | None = None) -> list[str]:
    """A few questions tailored to the current dataset, for the UI's suggestion buttons."""
    target = task.target if task is not None and getattr(task, "target", None) else None
    target_profile = profile.column(target) if target else None
    categoricals = [c for c in profile.columns if c.role == "categorical"]
    numerics = [c for c in profile.columns if c.role == "numeric" and c.name != target]
    examples: list[str] = []

    non_target_cats = [c for c in categoricals if c.name != target]
    if non_target_cats and non_target_cats[0].top_values:
        cat = non_target_cats[0]
        examples.append(f"Show rows where {cat.name} = {cat.top_values[0]['value']}")
    if target_profile is not None and target_profile.role == "categorical" and target_profile.top_values:
        classes = sorted(t["value"] for t in target_profile.top_values)
        examples.append(f"Show rows where {target} = {classes[-1]}")
    if non_target_cats and numerics:
        examples.append(f"Top 5 {non_target_cats[0].name} by average {numerics[0].name}")
    if target and target_profile is not None and target_profile.role == "categorical":
        examples.append(f"What drives {target}?")
    if len(examples) < 4 and numerics:
        examples.append(f"What is the average {numerics[0].name}?")
    if len(examples) < 4:
        examples.append("Which columns have missing values?")
    unique: list[str] = []
    for example in examples:
        if example not in unique:
            unique.append(example)
    return unique[:4]
