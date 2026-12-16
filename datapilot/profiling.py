"""Dataset profiling: understand any tabular dataset before modelling it."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

# Column names that usually mean "row identifier" rather than a feature.
ID_NAMES = {"id", "uuid", "index", "unnamed: 0"}
# Column-name fragments that suggest the values are dates/times.
DATE_HINTS = ("date", "time", "_at", "timestamp", "dob")


@dataclass
class ColumnProfile:
    """Everything DataPilot knows about a single column."""

    name: str
    role: str  # "numeric" | "categorical" | "datetime" | "text" | "id"
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    samples: list[Any] = field(default_factory=list)
    stats: dict[str, float | None] = field(default_factory=dict)
    top_values: list[dict[str, Any]] = field(default_factory=list)


def _round(value: Any, digits: int = 3) -> float | None:
    """Convert a value to a JSON-friendly rounded float, or None if not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _looks_like_id(name: str) -> bool:
    lowered = str(name).strip().lower()
    return (
        lowered in ID_NAMES
        or lowered.endswith("_id")
        or lowered.startswith("id_")
        or lowered == "id"
    )


def coerce_datetime_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Parse text columns whose names hint at dates/times when they mostly parse."""
    out = df.copy()
    converted: list[str] = []
    for col in out.columns:
        if not is_string_dtype(out[col]) and out[col].dtype != object:
            continue
        if not any(hint in str(col).lower() for hint in DATE_HINTS):
            continue
        non_null = int(out[col].notna().sum())
        if non_null == 0:
            continue
        parsed = pd.to_datetime(out[col], errors="coerce", format="mixed")
        if parsed.notna().sum() / non_null >= 0.9:
            out[col] = parsed
            converted.append(str(col))
    return out, converted


def _classify_role(name: str, series: pd.Series) -> str:
    """Assign a simple, human-meaningful role to a column."""
    if _looks_like_id(name):
        return "id"
    if is_datetime64_any_dtype(series):
        return "datetime"
    if is_bool_dtype(series):
        return "categorical"
    if is_numeric_dtype(series):
        return "numeric"

    non_null = series.dropna()
    if len(non_null) == 0:
        return "categorical"

    as_text = non_null.astype(str)
    avg_length = float(as_text.str.len().mean())
    unique = int(non_null.nunique())

    # Free-form text (long strings, reviews, descriptions...).
    if avg_length > 40:
        return "text"
    # Every row unique strongly suggests an identifier (email, name, reference...).
    if unique == len(non_null) and unique >= 20:
        return "id"
    return "categorical"


def _column_profile(name: str, series: pd.Series, n_rows: int) -> ColumnProfile:
    non_null = series.dropna()
    missing_count = int(series.isna().sum())
    missing_pct = round(100.0 * missing_count / n_rows, 1) if n_rows else 0.0
    unique_count = int(non_null.nunique())
    role = _classify_role(name, series)

    samples: list[Any] = []
    for value in non_null.drop_duplicates().head(3).tolist():
        if isinstance(value, (np.integer,)):
            samples.append(int(value))
        elif isinstance(value, (np.floating,)):
            samples.append(_round(value))
        elif isinstance(value, (np.bool_,)):
            samples.append(bool(value))
        else:
            samples.append(str(value)[:80])

    stats: dict[str, float | None] = {}
    top_values: list[dict[str, Any]] = []

    if role == "numeric":
        numeric = pd.to_numeric(non_null, errors="coerce")
        stats = {
            "mean": _round(numeric.mean()),
            "median": _round(numeric.median()),
            "std": _round(numeric.std()),
            "min": _round(numeric.min()),
            "max": _round(numeric.max()),
        }
    elif role in ("categorical", "text"):
        counts = non_null.astype(str).value_counts().head(5)
        total = len(non_null) or 1
        top_values = [
            {"value": str(value)[:80], "count": int(count), "pct": round(100.0 * int(count) / total, 1)}
            for value, count in counts.items()
        ]

    return ColumnProfile(
        name=str(name),
        role=role,
        dtype=str(series.dtype),
        missing_count=missing_count,
        missing_pct=missing_pct,
        unique_count=unique_count,
        samples=samples,
        stats=stats,
        top_values=top_values,
    )


@dataclass
class DatasetProfile:
    n_rows: int
    n_columns: int
    memory_kb: float
    duplicate_rows: int
    columns: list[ColumnProfile]
    warnings: list[str] = field(default_factory=list)
    datetime_converted: list[str] = field(default_factory=list)

    @property
    def numeric_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "numeric"]

    @property
    def categorical_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "categorical"]

    @property
    def datetime_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "datetime"]

    @property
    def id_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "id"]

    @property
    def text_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.role == "text"]

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_dataframe(df: pd.DataFrame, datetime_converted: list[str] | None = None) -> DatasetProfile:
    """Build a complete profile (shape, column roles, stats, quality warnings)."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 1)
    duplicate_rows = int(df.duplicated().sum())

    columns = [_column_profile(col, df[col], n_rows) for col in df.columns]
    warnings: list[str] = []

    if n_rows < 100:
        warnings.append(f"Small dataset ({n_rows} rows): model scores will be noisy.")
    if duplicate_rows > 0:
        warnings.append(f"{duplicate_rows} duplicate row(s) found.")
    if datetime_converted:
        warnings.append(
            "Parsed date/time columns: " + ", ".join(datetime_converted) + "."
        )

    for col in columns:
        if col.missing_pct >= 100.0:
            warnings.append(f"Column '{col.name}' is completely empty.")
        elif col.missing_pct >= 30.0:
            warnings.append(f"Column '{col.name}' has {col.missing_pct}% missing values.")
        elif col.missing_count > 0:
            warnings.append(f"Column '{col.name}' has {col.missing_pct}% missing values.")

        if col.role in ("numeric", "categorical") and col.unique_count <= 1 and col.missing_pct < 100.0:
            warnings.append(f"Column '{col.name}' has a single value and carries no information.")
        if col.role == "id":
            warnings.append(f"Column '{col.name}' looks like an identifier and will be ignored by models.")
        if col.role == "categorical" and col.unique_count > 50:
            warnings.append(
                f"Column '{col.name}' has {col.unique_count} categories; it may create many features."
            )

    return DatasetProfile(
        n_rows=n_rows,
        n_columns=n_cols,
        memory_kb=memory_kb,
        duplicate_rows=duplicate_rows,
        columns=columns,
        warnings=warnings,
        datetime_converted=list(datetime_converted or []),
    )
