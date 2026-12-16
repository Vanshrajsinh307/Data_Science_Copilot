"""End-to-end analysis pipeline: clean → profile → detect task → model → report."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from .insights import LLMConfig, Report, generate_report, llm_config_from_env
from .modeling import ModelingResult, train_and_compare
from .profiling import DatasetProfile, coerce_datetime_columns, profile_dataframe
from .task import AUTO_TARGET, NO_TARGET, TaskSpec, detect_task


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from headers and make duplicate names unique."""
    out = df.copy()
    counts: dict[str, int] = {}
    names: list[str] = []
    for column in out.columns:
        base = str(column).strip() or "column"
        counts[base] = counts.get(base, 0) + 1
        names.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    out.columns = names
    return out


@dataclass
class AnalysisResult:
    profile: DatasetProfile
    task: TaskSpec
    modeling: ModelingResult | None
    report: Report
    elapsed_seconds: float
    modeling_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_dataframe(
    df: pd.DataFrame,
    target: str = AUTO_TARGET,
    run_models: bool = True,
    llm: LLMConfig | None = None,
    use_llm: bool | None = None,
) -> AnalysisResult:
    """Run the full DataPilot analysis on a dataframe.

    Parameters
    ----------
    target:
        ``AUTO_TARGET`` to auto-select, ``NO_TARGET`` to explore only, or a column name.
    run_models:
        Set to False for a profile-only run.
    llm:
        Optional explicit LLM configuration. When omitted and ``use_llm`` is true
        the environment is checked via :func:`llm_config_from_env`.
    """
    started = time.perf_counter()
    if df is None or not isinstance(df, pd.DataFrame):
        raise TypeError("analyze_dataframe expects a pandas DataFrame.")
    if df.empty or df.shape[1] == 0:
        raise ValueError("The dataset is empty. Upload a CSV with at least one row and one column.")

    clean = _normalize_columns(df)
    coerced, converted = coerce_datetime_columns(clean)
    profile = profile_dataframe(coerced, converted)
    task = detect_task(coerced, profile, target)

    modeling: ModelingResult | None = None
    modeling_error: str | None = None
    if task.task_type != "none" and task.target is not None and run_models:
        try:
            modeling = train_and_compare(coerced, task.task_type, task.target, profile)
        except ValueError as exc:
            modeling_error = str(exc)
        except Exception as exc:  # noqa: BLE001 - surface friendly message, keep profile
            modeling_error = f"Modelling failed unexpectedly: {str(exc)[:200]}"

    llm_config = llm
    if llm_config is None and use_llm:
        llm_config = llm_config_from_env()

    report = generate_report(profile, task, modeling, modeling_error, llm=llm_config)

    return AnalysisResult(
        profile=profile,
        task=task,
        modeling=modeling,
        report=report,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        modeling_error=modeling_error,
    )
