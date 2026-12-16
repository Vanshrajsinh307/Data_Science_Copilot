"""Generative analysis: the LLM writes Python code, DataPilot runs it on the data.

This is what lets Ask DataPilot *generate* what the user asks for — custom
charts, filtered/sorted tables, derived columns, multi-group summaries, or a
prediction from the trained model — instead of only talking about pre-computed
facts.

Flow:
1. Build a short description of the dataset (schema, stats, trained model).
2. Ask the LLM for a JSON reply: ``{"explanation": "...", "code": "..."}``.
3. Run the code locally in a restricted namespace (no file/network access)
   with ``df`` (the real dataset), ``pd``, ``np``, ``plt``, ``target``,
   ``classes`` and ``model`` (the fitted winning pipeline) available.
4. Capture the ``result`` variable (table / scalar / text) and any matplotlib
   figures, and return them as a :class:`~datapilot.qa.QAAnswer`.
5. If the code raises, send the error back to the LLM once and retry.

Security note: the restricted namespace blocks the obvious escapes (dunder
attributes, file/network/OS modules, reading/writing files) and is fine for a
local, single-user app. It is **not** a hardened sandbox — only configure an
LLM provider you trust.
"""

from __future__ import annotations

import builtins
import io
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .insights import LLMConfig, _parse_json_object, chat_completion
from .modeling import ModelingResult
from .profiling import DatasetProfile

MAX_TABLE_ROWS = 200
EXEC_TIMEOUT_SECONDS = 25.0
MAX_ATTEMPTS = 2
MAX_HISTORY_ITEMS = 4

_ALLOWED_IMPORT_ROOTS = {
    "math",
    "datetime",
    "re",
    "json",
    "collections",
    "itertools",
    "statistics",
    "decimal",
    "fractions",
    "pandas",
    "numpy",
    "matplotlib",
    "sklearn",
    "scipy",
}

_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
    "format", "frozenset", "int", "isinstance", "issubclass", "iter", "len", "list",
    "map", "max", "min", "next", "pow", "print", "range", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip", "chr", "ord", "hash", "repr",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
    "ArithmeticError", "LookupError", "RuntimeError", "AttributeError", "NameError",
)

# Substrings that must never appear in generated code. ``__`` also blocks dunder escapes.
_FORBIDDEN_CODE = re.compile(
    r"(__|"
    r"\b(open|exec|eval|compile|input|getattr|setattr|delattr|globals|locals|vars|breakpoint)\s*\(|"
    r"\b(os|sys|subprocess|shutil|pathlib|socket|requests|urllib|httpx|pickle|marshal|ctypes|importlib)\b|"
    r"\.(savefig|to_csv|to_excel|to_pickle|to_parquet|to_json|to_sql|read_csv|read_excel|read_pickle|read_parquet|read_json|read_sql)\s*\()"
)


@dataclass
class CodeExecution:
    result: Any = None
    charts: list[bytes] = field(default_factory=list)
    error: str | None = None


@dataclass
class _RunOutcome:
    answer_text: str = ""
    table: list[dict[str, Any]] | None = None
    charts: list[bytes] = field(default_factory=list)
    rows_matched: int | None = None
    code: str | None = None
    note: str | None = None
    kind: str = "code"


# ---------------------------------------------------------------------------
# Restricted execution
# ---------------------------------------------------------------------------

def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: tuple = (), level: int = 0) -> Any:
    if level != 0:
        raise ImportError("relative imports are not allowed here")
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"importing '{name}' is not allowed here")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _build_namespace(
    df: pd.DataFrame,
    modeling: ModelingResult | None,
    target: str | None,
    classes: list[str] | None,
) -> dict[str, Any]:
    safe_builtins: dict[str, Any] = {
        name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES if hasattr(builtins, name)
    }
    safe_builtins["__import__"] = _safe_import
    model = getattr(modeling, "fitted_pipeline", None) if modeling is not None else None
    return {
        "__builtins__": safe_builtins,
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "plt": plt,
        "target": target,
        "classes": list(classes) if classes else None,
        "model": model,
        "result": None,
    }


def execute_generated_code(
    code: str,
    df: pd.DataFrame,
    *,
    modeling: ModelingResult | None = None,
    target: str | None = None,
    classes: list[str] | None = None,
    timeout: float = EXEC_TIMEOUT_SECONDS,
) -> CodeExecution:
    """Run LLM-written analysis code locally against ``df`` in a restricted namespace."""
    code = (code or "").strip()
    if not code:
        return CodeExecution(error="the generated code was empty")
    forbidden = _FORBIDDEN_CODE.search(code)
    if forbidden:
        return CodeExecution(
            error=f"the generated code used something that is not allowed here ({forbidden.group(0).strip()!r})"
        )

    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            plt.close("all")
            namespace = _build_namespace(df, modeling, target, classes)
            exec(compile(code, "<datapilot-generated>", "exec"), namespace, namespace)
            charts: list[bytes] = []
            for number in list(plt.get_fignums()):
                figure = plt.figure(number)
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
                charts.append(buffer.getvalue())
            plt.close("all")
            box["result"] = namespace.get("result")
            box["charts"] = charts
        except Exception as exc:  # noqa: BLE001 - reported back to the LLM / user
            plt.close("all")
            box["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return CodeExecution(
            error=f"the generated code took longer than {int(timeout)} seconds and was stopped"
        )
    if "error" in box:
        return CodeExecution(error=str(box["error"])[:500])
    return CodeExecution(result=box.get("result"), charts=list(box.get("charts") or []))


# ---------------------------------------------------------------------------
# Turning the code result into something displayable
# ---------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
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
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return round(value, 6)
    if isinstance(value, (bool, int, str)):
        return value
    return str(value)


def _table_from_result(value: Any) -> tuple[list[dict[str, Any]] | None, str | None, bool]:
    """Convert the ``result`` variable into (table records, scalar/text, truncated)."""
    if value is None:
        return None, None, False
    if isinstance(value, pd.DataFrame):
        frame = value
    elif isinstance(value, pd.Series):
        frame = value.to_frame(name=str(value.name) if value.name is not None else "value")
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()
    elif isinstance(value, dict):
        scalars_only = all(
            not isinstance(v, (list, tuple, dict, set, pd.Series, pd.DataFrame, np.ndarray))
            for v in value.values()
        )
        frame = pd.DataFrame([value]) if scalars_only else pd.DataFrame(value)
    elif isinstance(value, (list, tuple, np.ndarray)):
        try:
            frame = pd.DataFrame(value)
        except Exception:
            return None, str(value), False
    elif isinstance(value, str):
        return None, value, False
    elif isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)):
        return None, f"Result: {_plain(value)}", False
    else:
        return None, str(value), False

    frame = frame.copy()
    frame.columns = [str(c) for c in frame.columns]
    truncated = len(frame) > MAX_TABLE_ROWS
    frame = frame.head(MAX_TABLE_ROWS)
    records = [
        {str(col): _plain(val) for col, val in zip(frame.columns, row)}
        for row in frame.itertuples(index=False, name=None)
    ]
    return records, None, truncated


def _outcome_from_execution(execution: CodeExecution, code: str, explanation: str) -> _RunOutcome:
    records, scalar_text, truncated = _table_from_result(execution.result)
    charts = list(execution.charts)
    notes: list[str] = []

    answer = explanation.strip()
    if scalar_text:
        answer = (answer + "\n\n" + scalar_text).strip() if answer else scalar_text
    if records is not None and len(records) == 0:
        empty_line = "The code ran successfully but produced an empty table (0 rows)."
        answer = (answer + "\n\n" + empty_line).strip() if answer else empty_line
    if truncated:
        notes.append(f"The table has more than {MAX_TABLE_ROWS} rows; only the first {MAX_TABLE_ROWS} are shown.")
    if charts:
        notes.append(f"{len(charts)} chart(s) generated locally from the executed code.")
    if not answer and not records and not charts:
        answer = "The code ran, but produced no output. Try rephrasing the request."

    return _RunOutcome(
        answer_text=answer,
        table=records if records else None,
        charts=charts,
        rows_matched=len(records) if records is not None else None,
        code=code,
        note=" ".join(notes) or None,
    )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _schema_text(profile: DatasetProfile, modeling: ModelingResult | None, target: str | None) -> str:
    lines = [f"Dataset shape: {profile.n_rows:,} rows x {profile.n_columns} columns."]
    lines.append("Columns (use these exact names):")
    for column in profile.columns:
        parts = [f"role={column.role}", f"missing={column.missing_pct}%", f"unique={column.unique_count}"]
        if column.stats:
            stat_bits = [
                f"{key}={col_value:g}"
                for key, col_value in column.stats.items()
                if col_value is not None
            ]
            if stat_bits:
                parts.append("stats: " + ", ".join(stat_bits))
        if column.top_values:
            parts.append(
                "top values: "
                + ", ".join(f"{t['value']} ({t['pct']}%)" for t in column.top_values[:4])
            )
        if column.samples and column.role in ("datetime", "id", "text"):
            parts.append("examples: " + ", ".join(str(s) for s in column.samples[:2]))
        lines.append(f"- {column.name}: " + "; ".join(parts))

    if modeling is not None:
        best = modeling.best()
        lines.append(
            f"\nAnalysis target: {modeling.target} ({modeling.task_type}). "
            f"Best model: {modeling.best_model} ({modeling.metric_label} "
            f"{best.cv_mean if best else 'n/a'} cross-validated). "
            f"Feature columns the model expects: {', '.join(modeling.features)}."
        )
        if modeling.classes:
            lines.append(
                "model is a fitted scikit-learn Pipeline with .predict() and .predict_proba(). "
                f"Its classes_ are {modeling.classes}; predict_proba columns follow model.classes_."
            )
    elif target:
        lines.append(f"\nTarget mentioned in the session: {target}")
    else:
        lines.append("\nNo model has been trained for this dataset.")
    return "\n".join(lines)


def _history_text(history: list[Any] | None) -> str:
    if not history:
        return ""
    recent = list(history)[-MAX_HISTORY_ITEMS:]
    lines: list[str] = []
    for item in recent:
        question = str(getattr(item, "question", "") or "").strip()
        if not question:
            continue
        answer = str(getattr(item, "answer", "") or "").strip().replace("\n", " ")
        if len(answer) > 240:
            answer = answer[:240] + "…"
        lines.append(f"- Earlier question: {question}")
        if answer:
            lines.append(f"  Earlier answer: {answer}")
        code = getattr(item, "code", None)
        if code:
            snippet = " ".join(str(code).split())[:220]
            lines.append(f"  Code used: {snippet}")
    if not lines:
        return ""
    return (
        "Earlier conversation (context only — use it when the new question refers to it, e.g. "
        "\"now filter to ...\" or \"make it a line chart\"):\n" + "\n".join(lines)
    )


def _system_prompt(dataset_text: str, history_text: str) -> str:
    parts = [
        "You are DataPilot's generative analyst. You turn the user's request about a pandas "
        "DataFrame into Python code that DataPilot runs locally on the real dataset, and you "
        "explain in plain English what the code does.",
        "",
        "Runtime available to the code:",
        "- df: pandas DataFrame, the dataset already loaded (never try to read a file)",
        "- pd, np: pandas and numpy; plt: matplotlib.pyplot (Agg backend)",
        "- target: prediction target column name (string) or None",
        "- classes: list of target class labels for classification, or None",
        "- model: a fitted scikit-learn Pipeline that predicts `target` from raw feature columns "
        "(has .predict(), .predict_proba(), .classes_), or None",
        "- Restricted builtins (len, range, sum, min, max, sorted, round, enumerate, zip, list, "
        "dict, print, ...). No os, sys, open, file or network access. Allowed imports: math, "
        "datetime, re, json, collections, itertools, statistics, decimal, fractions, pandas, "
        "numpy, matplotlib, sklearn, scipy.",
        "",
        "Code rules:",
        "- Put the main table/answer in a variable named result (DataFrame, Series, dict, list, "
        "or a single value). DataFrame results are shown to the user as a table.",
        "- For any chart, create matplotlib figures with plt.figure()/plt.subplots() and add a "
        "clear title and axis labels. Every open figure is captured and shown to the user "
        "automatically. Never call plt.savefig(), plt.close(), or plt.show().",
        "- Do not use print() for the answer; assign to result instead.",
        "- Use the exact column names from the schema; column names may contain spaces or "
        "underscores. Handle missing values (dropna/fillna/groupby default) so the code does not "
        "crash. For time-series charts, convert date-like columns with pd.to_datetime and sort "
        "them first.",
        "- For a prediction request, build a one-row DataFrame with ALL model feature columns "
        "(using the model schema above), call model.predict(row) / model.predict_proba(row), and "
        "put the predicted label/probability in result. Use sensible values for features the user "
        "did not mention only if they are needed, and mention that in the explanation.",
        "- Keep the code short, deterministic and robust; never invent numbers — results are "
        "computed after you respond.",
        "",
        'Reply with ONLY a JSON object (no markdown fences): {"explanation": "<1-3 plain-English '
        'sentences about what the code does>", "code": "<python code as one string>"}. '
        'If the request is purely conceptual or cannot be answered from the dataset, return '
        '{"explanation": "<your short answer or what is missing>", "code": ""} instead.',
        "",
        "Dataset schema:",
        dataset_text,
    ]
    if history_text:
        parts.extend(["", history_text])
    return "\n".join(parts)


def _ask_llm_for_code(
    llm: LLMConfig,
    system: str,
    question: str,
    hint_text: str | None,
) -> tuple[str, str]:
    user = "User request: " + question
    if hint_text:
        user += (
            "\n\nFor context, DataPilot's rule engine already computed this (you may rely on it "
            "or write code that shows it more clearly):\n" + hint_text
        )
    reply = chat_completion(llm, system, user, timeout=max(llm.timeout, 90.0))
    text = (reply or "").strip()
    if not text:
        return "", ""
    try:
        parsed = _parse_json_object(text)
    except Exception:
        # Not JSON — treat the reply as a plain-text explanation with no code.
        return text, ""
    explanation = str(parsed.get("explanation", "") or "").strip()
    code = parsed.get("code", "")
    if isinstance(code, list):
        code = "\n".join(str(line) for line in code)
    elif not isinstance(code, str):
        code = "" if code is None else str(code)
    return explanation, code.strip()


def _repair_prompt(question: str, code: str, error: str) -> str:
    return (
        f"User request: {question}\n\n"
        "Your previous code failed when DataPilot ran it.\n"
        f"Previous code:\n{code}\n\n"
        f"Error:\n{error}\n\n"
        "Fix the code so it works on the real DataFrame. Reply with ONLY the JSON object "
        '{"explanation": "...", "code": "..."} using the same rules as before.'
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def generated_answer(
    df: pd.DataFrame,
    profile: DatasetProfile,
    question: str,
    *,
    modeling: ModelingResult | None = None,
    target: str | None = None,
    llm: LLMConfig | None = None,
    history: list[Any] | None = None,
    hint_text: str | None = None,
) -> Any | None:
    """Answer ``question`` by having the LLM write and run analysis code.

    Returns a :class:`~datapilot.qa.QAAnswer`, or ``None`` when no LLM is
    configured (the caller then falls back to the offline help answer).
    ``hint_text`` is optional context from the rule engine (e.g. a computed
    answer) passed along to the LLM.
    """
    if llm is None:
        return None

    # Imported lazily to avoid a circular import at module load time.
    from .qa import QAAnswer, _help_text

    dataset_text = _schema_text(profile, modeling, target)
    system = _system_prompt(dataset_text, _history_text(history))
    classes = list(modeling.classes) if modeling is not None and modeling.classes else None

    try:
        explanation, code = _ask_llm_for_code(llm, system, question, hint_text)
    except Exception as exc:  # noqa: BLE001 - never let Q&A crash the app
        reason = (str(exc) or exc.__class__.__name__)[:180]
        return QAAnswer(
            question=question,
            answer=_help_text(profile, target, llm_available=True),
            kind="help",
            note=f"The LLM call failed ({reason}).",
        )

    if not code:
        if explanation:
            return QAAnswer(question=question, answer=explanation, kind="llm", source="llm", model=llm.model)
        return QAAnswer(
            question=question,
            answer=_help_text(profile, target, llm_available=True),
            kind="help",
            note="The LLM returned an empty answer.",
        )

    execution: CodeExecution | None = None
    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        execution = execute_generated_code(
            code, df, modeling=modeling, target=target, classes=classes
        )
        if execution.error is None:
            break
        last_error = execution.error
        if attempt == MAX_ATTEMPTS - 1:
            break
        # Ask the LLM once to repair the failing code.
        try:
            reply = chat_completion(llm, system, _repair_prompt(question, code, last_error), timeout=max(llm.timeout, 90.0))
            parsed = _parse_json_object(reply or "")
        except Exception as exc:  # noqa: BLE001
            last_error = f"{last_error} (repair attempt failed: {str(exc)[:120]})"
            break
        new_explanation = str(parsed.get("explanation", "") or "").strip()
        new_code = parsed.get("code", "")
        if not isinstance(new_code, str) or not new_code.strip():
            last_error = f"{last_error} (the repair reply did not contain code)"
            break
        code = new_code.strip()
        if new_explanation:
            explanation = new_explanation

    if execution is None or execution.error is not None:
        return QAAnswer(
            question=question,
            answer=(
                "I wrote code for that request, but it failed when run on the dataset, "
                "and the automatic repair did not fix it."
            ),
            kind="code",
            source="llm",
            model=llm.model,
            code=code,
            note=f"Code execution error: {last_error[:300]}",
        )

    outcome = _outcome_from_execution(execution, code, explanation)
    return QAAnswer(
        question=question,
        answer=outcome.answer_text,
        kind=outcome.kind,
        source="llm",
        model=llm.model,
        table=outcome.table,
        rows_matched=outcome.rows_matched,
        note=outcome.note,
        code=outcome.code,
        charts=outcome.charts,
    )
