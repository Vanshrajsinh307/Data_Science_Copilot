"""Automatic task detection: pick a target column and decide what kind of ML problem it is."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from .profiling import ColumnProfile, DatasetProfile

AUTO_TARGET = "__auto__"
NO_TARGET = "__none__"

# Names that commonly appear for the column a user wants to predict.
_TARGET_HINTS = {
    "target", "label", "class", "outcome", "result", "y",
    "churn", "survived", "default", "fraud", "spam", "approved",
    "converted", "purchased", "price", "cost", "amount", "value",
    "salary", "sales", "revenue", "profit", "score", "rating",
    "demand", "mpg", "fare", "temperature", "count", "returned",
}
_UNSUPPORTED_TARGET_ROLES = {"id", "datetime", "text"}
_TINY_TARGET_CLASSES = 10


@dataclass
class TaskSpec:
    task_type: str  # "classification" | "regression" | "none"
    target: str | None
    reason: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    n_classes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_whole_number_target(df: pd.DataFrame, column: str) -> bool:
    """True when a numeric column only holds whole numbers (0/1 flags, grades...)."""
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        return False
    return bool(((series % 1) == 0).all())


def infer_task_type(df: pd.DataFrame, column_profile: ColumnProfile) -> str:
    """Decide classification vs regression for a target column."""
    if column_profile.role == "categorical":
        return "classification"
    if column_profile.role == "numeric":
        # A handful of integer values behaves like a label, not a quantity.
        if column_profile.unique_count <= _TINY_TARGET_CLASSES and _is_whole_number_target(df, column_profile.name):
            return "classification"
        return "regression"
    raise ValueError(
        f"'{column_profile.name}' is a {column_profile.role} column and cannot be used as a prediction target. "
        "Pick a numeric or categorical column instead."
    )


def _score_candidate(column: ColumnProfile, position: int, total: int) -> float | None:
    """Heuristic score for how likely a column is the intended prediction target."""
    if column.role in _UNSUPPORTED_TARGET_ROLES:
        return None
    if column.missing_pct >= 50.0 or column.unique_count < 2:
        return None

    lowered = column.name.strip().lower()
    score = 0.0

    if lowered in _TARGET_HINTS:
        score += 3.0

    if column.role == "categorical":
        if 2 <= column.unique_count <= 20:
            score += 2.0
        elif column.unique_count <= 50:
            score += 0.5
        else:
            score -= 1.5
    else:
        # Numeric columns are plausible either way; reward continuous ones slightly.
        score += 0.6

    if total > 1:
        # Targets are often placed last (or near the end) in spreadsheets.
        score += 0.3 * (position / (total - 1))
        if position == total - 1:
            score += 1.0
    else:
        score += 0.3

    return round(score, 2)


def _candidate_task_type(df: pd.DataFrame, column: ColumnProfile) -> str:
    if column.role == "categorical":
        return "classification"
    if column.unique_count <= _TINY_TARGET_CLASSES and _is_whole_number_target(df, column.name):
        return "classification"
    return "regression"


def detect_task(df: pd.DataFrame, profile: DatasetProfile, target: str = AUTO_TARGET) -> TaskSpec:
    """Resolve the requested target into a concrete TaskSpec.

    ``target`` may be ``AUTO_TARGET`` (pick the best candidate), ``NO_TARGET``
    (explore only) or an explicit column name.
    """
    scored: list[dict[str, Any]] = []
    total = len(profile.columns)
    for position, column in enumerate(profile.columns):
        score = _score_candidate(column, position, total)
        if score is None:
            continue
        scored.append(
            {
                "name": column.name,
                "score": score,
                "role": column.role,
                "unique_count": column.unique_count,
                "task_type": _candidate_task_type(df, column),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    candidates = scored[:5]

    if target == NO_TARGET:
        return TaskSpec(
            task_type="none",
            target=None,
            reason="No target selected — running exploratory analysis only.",
            candidates=candidates,
        )

    if target == AUTO_TARGET:
        if not candidates:
            return TaskSpec(
                task_type="none",
                target=None,
                reason="No column looks like a sensible prediction target. Pick one manually to train models.",
                candidates=[],
            )
        chosen = candidates[0]["name"]
        column = profile.column(chosen)
        assert column is not None
        task_type = infer_task_type(df, column)
        return TaskSpec(
            task_type=task_type,
            target=chosen,
            reason=f"Auto-selected '{chosen}' as the target ({column.role}, {column.unique_count} distinct values).",
            candidates=candidates,
            n_classes=column.unique_count if task_type == "classification" else None,
        )

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in the dataset.")

    column = profile.column(target)
    if column is None:
        raise ValueError(f"Target column '{target}' is not available in the profile.")

    if column.role in _UNSUPPORTED_TARGET_ROLES:
        raise ValueError(
            f"'{target}' is a {column.role} column and cannot be used as a prediction target. "
            "Pick a numeric or categorical column instead."
        )
    if column.unique_count < 2:
        raise ValueError(
            f"Target column '{target}' has fewer than two distinct values, so there is nothing to learn."
        )

    task_type = infer_task_type(df, column)
    if task_type == "classification" and column.unique_count > 100:
        raise ValueError(
            f"Target column '{target}' has {column.unique_count} distinct values, which is too many for "
            "classification. Treat it as an identifier, or pick a different target."
        )

    return TaskSpec(
        task_type=task_type,
        target=target,
        reason=f"User-selected target '{target}' ({column.role}, {column.unique_count} distinct values).",
        candidates=candidates,
        n_classes=column.unique_count if task_type == "classification" else None,
    )
