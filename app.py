"""DataPilot — the Streamlit interface for Data Science Copilot.

Run locally:
    .venv\\Scripts\\streamlit run app.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from datapilot import (  # noqa: E402
    AUTO_TARGET,
    NO_TARGET,
    AnalysisResult,
    Report,
    analyze_dataframe,
    ask,
    example_questions,
    generate_report,
    llm_config_from_env,
)
from datapilot.insights import LLMConfig  # noqa: E402
from datapilot.qa import QAAnswer  # noqa: E402

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"
SAMPLE_FILES = {
    "Customer churn — classification (650 rows)": "customer_churn.csv",
    "House prices — regression (520 rows)": "house_prices.csv",
    "Iris species — multi-class (150 rows)": "iris.csv",
}

ACCENT = "#2563EB"
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "f1_macro": "Macro F1",
    "f1_weighted": "Weighted F1",
    "r2": "R²",
    "mae": "MAE",
    "rmse": "RMSE",
}
METRIC_ORDER = ["roc_auc", "accuracy", "precision", "recall", "f1", "f1_macro", "f1_weighted", "r2", "mae", "rmse"]
METRIC_HELP = {
    "roc_auc": "Measures how well the model separates the two classes. 0.5 = coin flip, 1.0 = perfect.",
    "accuracy": "Share of predictions that are correct. Can be misleading when classes are imbalanced.",
    "precision": "When the model predicts the positive class, how often is it right?",
    "recall": "Share of actual positive cases that the model catches.",
    "f1": "Harmonic mean of precision and recall — useful when classes are imbalanced.",
    "f1_macro": "F1 averaged over all classes, treating every class equally.",
    "f1_weighted": "F1 averaged over classes, weighted by how common each class is.",
    "r2": "Share of the target's variation explained by the model. 1.0 = perfect; 0 = no better than predicting the average.",
    "mae": "Mean absolute error, in the target's own units (e.g. dollars). Lower is better.",
    "rmse": "Like MAE but penalises large mistakes more heavily. Lower is better.",
}
GENERAL_HELP = [
    ("Cross-validation (CV)", "The training data is split into folds; the model is scored on each held-out fold and the scores are averaged. More reliable than a single split."),
    ("Hold-out test set", "A slice of the data never shown to the model during training, used for the final check. Reported scores in the Models tab come from here."),
    ("Baseline", "A deliberately simple model (always predict the most common class or the average). A useful model should clearly beat it."),
    ("Train vs hold-out gap", "A large gap (train much higher than test) is a warning sign of overfitting — memorising instead of learning."),
]

CSS = """
<style>
.hero { padding: 2.3rem 2.2rem; border-radius: 20px; background: linear-gradient(135deg, #0B1220 0%, #1E3A8A 60%, #2563EB 100%); color: #FFFFFF; margin-bottom: 1.3rem; }
.hero .pill { display: inline-block; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; background: rgba(255,255,255,0.14); color: #DBEAFE; padding: 0.28rem 0.7rem; border-radius: 999px; margin-bottom: 1rem; }
.hero h1 { font-size: 2.45rem; line-height: 1.12; margin: 0 0 0.7rem 0; color: #FFFFFF; font-weight: 800; }
.hero p { font-size: 1.05rem; line-height: 1.55; color: #E2E8F0; margin: 0; max-width: 48rem; }
.feature { border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.15rem 1.25rem; background: #FFFFFF; min-height: 132px; }
.feature .icon { font-size: 1.35rem; margin-bottom: 0.4rem; }
.feature h3 { font-size: 1.02rem; margin: 0 0 0.4rem 0; color: #0F172A; }
.feature p { font-size: 0.9rem; color: #475569; line-height: 1.5; margin: 0; }
.howto { border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.1rem 1.3rem; background: #F8FAFC; margin-top: 1.1rem; }
.howto h3 { font-size: 1rem; margin: 0 0 0.3rem 0; color: #0F172A; }
.howto ol { margin: 0.3rem 0 0 1.1rem; padding: 0; }
.howto li { font-size: 0.93rem; color: #334155; line-height: 1.65; }
</style>
"""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_sample(filename: str) -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DIR / filename)


@st.cache_data(show_spinner=False)
def _load_csv_bytes(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding)
        except UnicodeDecodeError as exc:  # try the next encoding
            last_error = exc
    raise ValueError(f"could not decode the file ({last_error})")


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

def _score(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _metric_value(key: str, value: float | None) -> str:
    if value is None:
        return "—"
    if key in ("mae", "rmse"):
        magnitude = abs(value)
        return f"{value:,.0f}" if magnitude >= 1000 else f"{value:,.2f}"
    return f"{value:.3f}"


def _plain_number(value: float | None) -> str:
    if value is None:
        return "—"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.2f}"
    return f"{value:.3f}"


# ---------------------------------------------------------------------------
# Matplotlib charts
# ---------------------------------------------------------------------------

def _style_axes(ax: Any, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)


def _shorten(label: str, limit: int = 24) -> str:
    return label if len(label) <= limit else label[: limit - 1] + "…"


def _barh_figure(
    items: list[tuple[str, float]],
    value_suffix: str = "%",
    xlabel: str = "Relative importance (%)",
    color: str = ACCENT,
) -> plt.Figure:
    labels = [_shorten(str(label)) for label, _ in items]
    values = [float(value) for _, value in items]
    height = max(2.4, 0.42 * len(items) + 0.9)
    fig, ax = plt.subplots(figsize=(6.4, height), dpi=140)
    bars = ax.barh(labels, values, color=color, height=0.62)
    top = max(values) if values else 1.0
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + top * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,.1f}{value_suffix}",
            va="center",
            fontsize=8.5,
            color="#334155",
        )
    ax.set_xlim(0, top * 1.22 if top > 0 else 1)
    ax.set_xlabel(xlabel, fontsize=9, color="#475569")
    _style_axes(ax, grid_axis="x")
    fig.tight_layout()
    return fig


def _importance_figure(importances: list[dict[str, Any]]) -> plt.Figure:
    items = [
        (str(item["feature"]), float(item["importance"]))
        for item in sorted(importances, key=lambda i: float(i["importance"]), reverse=True)[:8]
    ]
    return _barh_figure(items[::-1])


def _confusion_figure(confusion: dict[str, Any]) -> plt.Figure:
    labels = [str(label) for label in confusion["labels"]]
    matrix = np.asarray(confusion["matrix"], dtype=int)
    size = max(3.8, 0.62 * len(labels) + 1.7)
    fig, ax = plt.subplots(figsize=(size + 0.6, size), dpi=140)
    image = ax.imshow(matrix, cmap="Blues", aspect="auto")
    ticks = [_shorten(label, 14) for label in labels]
    ax.set_xticks(range(len(labels)), ticks, rotation=25 if max(len(t) for t in ticks) > 6 else 0, ha="right" if max(len(t) for t in ticks) > 6 else "center")
    ax.set_yticks(range(len(labels)), ticks)
    ax.set_xlabel("Predicted class", fontsize=9, color="#475569")
    ax.set_ylabel("Actual class", fontsize=9, color="#475569")
    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = int(matrix[row, col])
            ax.text(col, row, str(value), ha="center", va="center", fontsize=10, color="white" if value > threshold else "#0F172A", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors="#475569", labelsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _histogram_figure(series: pd.Series, column: str) -> plt.Figure:
    values = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    bins = int(min(30, max(8, np.sqrt(len(values)))))
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=140)
    ax.hist(values, bins=bins, color=ACCENT, edgecolor="white", linewidth=0.7)
    ax.set_xlabel(_shorten(column, 30), fontsize=9, color="#475569")
    ax.set_ylabel("Rows", fontsize=9, color="#475569")
    _style_axes(ax, grid_axis="y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _sidebar() -> dict[str, Any]:
    cfg = llm_config_from_env()
    st.sidebar.markdown("## ⚙️ Analysis setup")
    state: dict[str, Any] = {
        "df": None,
        "dataset_name": None,
        "signature": None,
        "target_choice": AUTO_TARGET,
        "use_llm": False,
        "cfg": cfg,
        "clicked": False,
    }

    mode = st.sidebar.radio(
        "Dataset source",
        ["Sample", "Upload CSV"],
        horizontal=True,
        key="source_mode",
    )

    df: pd.DataFrame | None = None
    dataset_name: str | None = None
    signature: str | None = None
    load_error: str | None = None

    if mode == "Sample":
        label = st.sidebar.selectbox("Sample dataset", list(SAMPLE_FILES), key="sample_choice")
        try:
            df = _load_sample(SAMPLE_FILES[label])
            dataset_name = SAMPLE_FILES[label]
            signature = f"sample:{dataset_name}"
        except Exception as exc:  # noqa: BLE001
            load_error = f"Could not load the sample dataset: {exc}"
    else:
        uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"], key="csv_upload")
        if uploaded is not None:
            try:
                raw = uploaded.getvalue()
                df = _load_csv_bytes(raw)
                dataset_name = uploaded.name
                signature = f"upload:{uploaded.name}:{len(raw)}"
            except Exception as exc:  # noqa: BLE001
                load_error = (
                    f"Could not read that CSV ({str(exc)[:140]}). "
                    "Check that it is a comma-separated file with a header row."
                )
        else:
            st.sidebar.caption("Choose a `.csv` file with a header row. Files stay local to this app.")

    if load_error:
        st.sidebar.error(load_error)

    if df is not None and signature is not None:
        st.sidebar.markdown(f"**{dataset_name}**")
        st.sidebar.caption(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
        if df.empty or df.shape[1] == 0:
            st.sidebar.error("The dataset appears to be empty.")
        else:
            options = ["Auto-detect target (recommended)", "Explore only (no modelling)"] + [
                str(c) for c in df.columns
            ]
            choice = st.sidebar.selectbox(
                "Prediction target",
                options,
                key=f"target_select::{signature}",
                help=(
                    "Auto-detect picks the column that most looks like a target, then chooses "
                    "classification or regression. You can also pick any column yourself."
                ),
            )
            if choice == options[0]:
                state["target_choice"] = AUTO_TARGET
            elif choice == options[1]:
                state["target_choice"] = NO_TARGET
            else:
                state["target_choice"] = choice

            state["use_llm"] = st.sidebar.checkbox(
                "Use LLM for the insight report",
                key=f"llm_toggle::{signature}",
                disabled=cfg is None,
                help=(
                    "When ticked, the optional generative-AI layer rewrites the report in plain "
                    "English from the numbers DataPilot computed. Without it, a deterministic "
                    "template report is used."
                ),
            )
            if cfg is None:
                st.sidebar.caption(
                    "LLM reports are off. Set `DATAPILOT_LLM_API_KEY` and `DATAPILOT_LLM_MODEL` "
                    "(optionally `DATAPILOT_LLM_BASE_URL`) to enable them."
                )
            else:
                st.sidebar.caption(
                    f"LLM ready: `{cfg.model}` (report only when ticked; Ask DataPilot uses it "
                    "for free-form requests)."
                )

            state["clicked"] = st.sidebar.button(
                "Analyze dataset",
                type="primary",
                width="stretch",
                key=f"analyze::{signature}",
            )
            state["df"] = df
            state["dataset_name"] = dataset_name
            state["signature"] = signature

    st.sidebar.divider()
    st.sidebar.caption(
        "DataPilot v0.1 · Data Science Copilot · "
        "[source on GitHub](https://github.com/Vanshrajsinh307/Data_Science_Copilot)"
    )
    return state


# ---------------------------------------------------------------------------
# Landing page
# ---------------------------------------------------------------------------

def _render_landing(df_loaded: bool, analysis_error: str | None) -> None:
    st.markdown(
        CSS
        + """
<div class="hero">
  <div class="pill">AI · ML · Generative AI</div>
  <h1>DataPilot — your Data Science Copilot</h1>
  <p>Drop in any CSV. DataPilot profiles the data, decides what kind of prediction problem it is,
  trains and compares several models, and explains what it found in plain English.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if analysis_error:
        st.error(f"Analysis could not run: {analysis_error}")
    if not df_loaded:
        st.info("Start in the sidebar: pick a built-in sample dataset, or upload your own CSV file.")
    elif not analysis_error:
        st.info("Dataset loaded. Choose a target in the sidebar (or keep auto-detect) and press **Analyze dataset**.")

    columns = st.columns(3)
    cards = [
        ("🔍", "1 · Profile the data", "Detects column types, missing values, duplicates and outliers in structure — for any tabular dataset."),
        ("🧪", "2 · Train & compare models", "Automatically picks classification or regression, then scores a baseline, linear model, random forest and gradient boosting."),
        ("📝", "3 · Explain the results", "Writes a grounded report with findings, recommendations and an optional LLM-written summary."),
    ]
    for column, (icon, title, body) in zip(columns, cards):
        with column:
            st.markdown(
                f'<div class="feature"><div class="icon">{icon}</div><h3>{title}</h3><p>{body}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
<div class="howto">
  <h3>How it works</h3>
  <ol>
    <li><b>Load data</b> — pick a synthetic sample or upload a CSV in the sidebar.</li>
    <li><b>Confirm the target</b> — auto-detect suggests the column to predict; override it if you like.</li>
    <li><b>Analyze</b> — DataPilot profiles, trains, compares and explains in one pass.</li>
    <li><b>Explore</b> — read the report and charts, then download the Markdown report or the raw JSON.</li>
    <li><b>Ask questions</b> — open <b>Ask DataPilot</b> to request filters, charts, top-N lists, new columns or predictions in plain English and get the result generated on your data.</li>
  </ol>
</div>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Results: shared pieces
# ---------------------------------------------------------------------------

def _profile_table(profile: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for c in profile.columns:
        if c.role == "numeric" and c.stats:
            summary = (
                f"mean {_plain_number(c.stats.get('mean'))} · median {_plain_number(c.stats.get('median'))} · "
                f"min {_plain_number(c.stats.get('min'))} · max {_plain_number(c.stats.get('max'))}"
            )
        elif c.top_values:
            summary = "Top: " + ", ".join(f"{t['value']} ({t['pct']}%)" for t in c.top_values[:3])
        elif c.samples:
            summary = "e.g. " + ", ".join(str(s) for s in c.samples[:3])
        else:
            summary = "all values missing"
        rows.append(
            {
                "Column": c.name,
                "Role": c.role,
                "Dtype": c.dtype,
                "Missing": f"{c.missing_pct:.1f}%",
                "Unique": c.unique_count,
                "Overview": summary,
                "Sample values": ", ".join(str(s) for s in c.samples[:3]),
            }
        )
    return pd.DataFrame(rows)


def _render_header(result: AnalysisResult, dataset_name: str) -> None:
    profile, task = result.profile, result.task
    st.markdown(f"### {dataset_name}")
    parts = [f"{profile.n_rows:,} rows · {profile.n_columns} columns"]
    if task.target:
        parts.append(f"Target: **{task.target}** ({task.task_type})")
    else:
        parts.append("Exploration only")
    parts.append(f"Finished in {result.elapsed_seconds:.1f}s")
    st.caption(" · ".join(parts))


def _render_overview(result: AnalysisResult, df: pd.DataFrame) -> None:
    profile, task, modeling = result.profile, result.task, result.modeling

    total_cells = max(1, profile.n_rows * profile.n_columns)
    missing_pct = 100.0 * sum(c.missing_count for c in profile.columns) / total_cells

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{profile.n_rows:,}")
    k2.metric("Columns", profile.n_columns)
    if modeling is not None:
        best = modeling.best()
        k3.metric("Best model", modeling.best_model or "—")
        k4.metric(
            f"Best CV {modeling.metric_label}",
            _score(best.cv_mean if best else None),
            delta=f"hold-out {_score(best.test_metrics.get(modeling.metric) if best else None)}",
            delta_color="off",
        )
    else:
        k3.metric("Task", "Explore only")
        k4.metric("Missing cells", f"{missing_pct:.1f}%")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Summary")
        st.write(result.report.summary)
        for finding in result.report.findings[:3]:
            st.markdown(f"- {finding}")
        if modeling is not None and modeling.best() is not None:
            st.caption(
                f"Train score {_score(modeling.best().train_score)} vs hold-out "
                f"{_score(modeling.best().test_metrics.get(modeling.metric))} on "
                f"{modeling.metric_label}. Full details are in the **Models** and **AI report** tabs."
            )
    with right:
        st.markdown("#### Data quality notes")
        if result.report.warnings:
            for warning in result.report.warnings[:8]:
                st.markdown(f"- {warning}")
            if len(result.report.warnings) > 8:
                st.caption(f"…and {len(result.report.warnings) - 8} more.")
        else:
            st.success("No data quality issues were detected.")

    with st.expander("Preview the data (first 10 rows)"):
        st.dataframe(df.head(10), width="stretch")


def _render_profile_tab(result: AnalysisResult, df: pd.DataFrame, signature: str) -> None:
    profile = result.profile
    st.markdown("#### Column profile")
    st.dataframe(_profile_table(profile), hide_index=True, width="stretch")
    st.caption(
        "Roles: numeric / categorical / datetime / text / id. Identifier, date and free-text columns "
        "are shown here but excluded from model features."
    )

    if profile.warnings:
        st.markdown("#### Data quality notes")
        for warning in profile.warnings:
            st.markdown(f"- {warning}")

    st.markdown("#### Inspect a column")
    column_name = st.selectbox(
        "Column",
        [c.name for c in profile.columns],
        key=f"inspect::{signature}",
        label_visibility="collapsed",
    )
    column = profile.column(column_name)
    if column is None:
        return

    if column.role == "numeric":
        series = pd.to_numeric(df[column_name], errors="coerce")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean", _plain_number(column.stats.get("mean")))
        s2.metric("Median", _plain_number(column.stats.get("median")))
        s3.metric("Min", _plain_number(column.stats.get("min")))
        s4.metric("Max", _plain_number(column.stats.get("max")))
        st.pyplot(_histogram_figure(series, column_name), clear_figure=True)
    elif column.top_values:
        pairs = [(t["value"], float(t["pct"])) for t in column.top_values[:5]][::-1]
        st.pyplot(
            _barh_figure(pairs, value_suffix="%", xlabel="Share of non-missing rows (%)"),
            clear_figure=True,
        )
        top_table = pd.DataFrame(column.top_values).rename(
            columns={"value": "Value", "count": "Rows", "pct": "Share (%)"}
        )
        st.dataframe(top_table, hide_index=True, width="stretch")
    else:
        st.write("Sample values:", ", ".join(str(s) for s in column.samples) or "—")
    st.caption(f"Role: {column.role} · dtype: {column.dtype} · missing: {column.missing_pct:.1f}% · unique: {column.unique_count}")


def _render_models_tab(result: AnalysisResult) -> None:
    modeling = result.modeling
    if modeling is None:
        st.info(
            "No model was trained for this run. "
            + (result.modeling_error or "Choose a target column in the sidebar and press Analyze dataset.")
        )
        if result.task.candidates:
            st.markdown("#### Automatic target candidates")
            st.caption("Higher score = the column looks more like the intended prediction target.")
            candidates = pd.DataFrame(result.task.candidates).rename(
                columns={"name": "Column", "score": "Score", "role": "Role", "unique_count": "Unique values", "task_type": "Likely task"}
            )
            st.dataframe(candidates, hide_index=True, width="stretch")
        return

    best = modeling.best()
    if best is None:
        st.warning("No successful model result is available.")
        return

    st.markdown("#### Model comparison")
    st.caption(
        f"Ranked by cross-validation {modeling.metric_label} on {modeling.n_train:,} training rows "
        f"(hold-out test set: {modeling.n_test:,} rows). The baseline is a deliberately simple model that "
        "a good model should clearly beat."
    )
    has_errors = any(m.error for m in modeling.models)
    rows: list[dict[str, Any]] = []
    for m in modeling.models:
        row: dict[str, Any] = {
            "Model": m.name,
            f"CV {modeling.metric_label}": "—" if m.cv_mean is None else _score(m.cv_mean),
            "CV std": "—" if m.cv_std is None else _score(m.cv_std),
            f"Hold-out {modeling.metric_label}": _score(m.test_metrics.get(modeling.metric)),
            "Recommended": "✅" if m.name == modeling.best_model else "",
            "Time (s)": m.seconds,
        }
        if has_errors:
            row["Notes"] = f"failed: {m.error[:70]}" if m.error else ""
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown(f"#### Best model: {best.name}")
    available = [key for key in METRIC_ORDER if key in best.test_metrics]
    if available:
        cols = st.columns(len(available))
        for col, key in zip(cols, available):
            col.metric(METRIC_LABELS[key], _metric_value(key, best.test_metrics.get(key)))
        st.caption("Hold-out test-set metrics for the recommended model.")
    st.caption(
        f"Training score ({modeling.metric_label}): {_score(best.train_score)} · "
        f"hold-out score: {_score(best.test_metrics.get(modeling.metric))} · "
        "a large gap between them would suggest overfitting."
    )
    if modeling.notes:
        for note in modeling.notes:
            st.caption(f"ℹ️ {note}")
    if result.task.reason:
        st.caption(f"Target: {result.task.reason}")

    has_importance = bool(best.importances)
    has_confusion = best.confusion is not None
    if has_importance and has_confusion:
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown("#### Feature importance")
            st.pyplot(_importance_figure(best.importances), clear_figure=True)
            st.caption("Share of the model's explanatory weight per input column (top 8). One-hot categories are summed back into their original column.")
        with right:
            st.markdown("#### Confusion matrix")
            st.pyplot(_confusion_figure(best.confusion), clear_figure=True)
            st.caption("Rows = actual class, columns = predicted class.")
    elif has_importance:
        st.markdown("#### Feature importance")
        st.pyplot(_importance_figure(best.importances), clear_figure=True)
        st.caption("Share of the model's explanatory weight per input column (top 8). One-hot categories are summed back into their original column.")
    elif has_confusion:
        st.markdown("#### Confusion matrix")
        st.pyplot(_confusion_figure(best.confusion), clear_figure=True)
        st.caption("Rows = actual class, columns = predicted class.")
    else:
        st.info("This model does not expose feature importance.")

    with st.expander("What do these metrics mean?"):
        for key in available:
            st.markdown(f"**{METRIC_LABELS[key]}** — {METRIC_HELP[key]}")
        for title, text in GENERAL_HELP:
            st.markdown(f"**{title}** — {text}")


def _render_report(report: Report) -> None:
    st.subheader(report.headline)
    st.write(report.summary)
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("#### Findings")
        for item in report.findings:
            st.markdown(f"- {item}")
    with right:
        st.markdown("#### Recommendations")
        if report.recommendations:
            for item in report.recommendations:
                st.markdown(f"- {item}")
        else:
            st.caption("No specific recommendations.")
    if report.warnings:
        with st.expander(f"Warnings & data quality notes ({len(report.warnings)})"):
            for warning in report.warnings:
                st.markdown(f"- {warning}")


def _render_report_tab(
    result: AnalysisResult,
    dataset_name: str,
    signature: str,
    cfg: LLMConfig | None,
) -> None:
    report = result.report
    override = st.session_state.get("llm_override")
    if override and override.get("sig") == signature:
        report = override["report"]

    if report.source == "llm" and report.model:
        st.success(f"AI-written report by `{report.model}`, grounded in DataPilot's computed facts.")
    else:
        st.info(
            "Deterministic template report — built from the computed numbers without calling an LLM. "
            "No generative AI was used for this text."
        )

    if cfg is not None and report.source != "llm":
        if st.button(f"✨ Regenerate this report with {cfg.model}", key=f"regen::{signature}"):
            with st.spinner("Asking the LLM to rewrite the report…"):
                new_report = generate_report(
                    result.profile,
                    result.task,
                    result.modeling,
                    result.modeling_error,
                    llm=cfg,
                )
            st.session_state["llm_override"] = {"sig": signature, "report": new_report}
            report = new_report
            if report.source == "llm":
                st.success(f"AI-written report by `{report.model}`, grounded in DataPilot's computed facts.")
            else:
                st.info("The LLM call did not succeed, so the deterministic template report is shown below.")
    elif cfg is None:
        st.caption(
            "Optional: set `DATAPILOT_LLM_API_KEY` and `DATAPILOT_LLM_MODEL` (plus "
            "`DATAPILOT_LLM_BASE_URL` for a non-OpenAI-compatible provider) to let an LLM rewrite this report."
        )

    _render_report(report)

    st.divider()
    stem = Path(dataset_name).stem or "dataset"
    payload = result.to_dict()
    payload["report"] = report.to_dict()
    json_text = json.dumps(payload, indent=2, default=str, ensure_ascii=False)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇️ Download report (Markdown)",
            data=report.to_markdown(),
            file_name=f"{stem}_datapilot_report.md",
            mime="text/markdown",
            key=f"dl_md::{signature}",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download full results (JSON)",
            data=json_text,
            file_name=f"{stem}_datapilot_results.json",
            mime="application/json",
            key=f"dl_json::{signature}",
            width="stretch",
        )


def _render_ask_tab(
    result: AnalysisResult,
    df: pd.DataFrame,
    signature: str,
    cfg: LLMConfig | None,
) -> None:
    profile, modeling, target = result.profile, result.modeling, result.task.target
    history_key = f"ask_history::{signature}"
    history: list[QAAnswer] = st.session_state.setdefault(history_key, [])

    st.markdown("#### Ask anything about this dataset")
    if cfg is not None:
        st.caption(
            "Counts, filters, top-N lists, averages, rates, grouped comparisons, charts and drivers "
            "of the target are answered instantly by the rule-based engine, computed straight from "
            "the CSV. Anything else (custom charts, new columns, multi-step analysis, a prediction "
            "for a specific row) is sent to the configured LLM, which writes Python code that "
            "DataPilot runs locally on the real dataset and shows you the resulting chart, table "
            "and code."
        )
        prefer_llm = st.toggle(
            f"Let the LLM ({cfg.model}) generate every answer",
            value=False,
            key=f"ask_llm::{signature}",
            help="Off: recognised requests are answered instantly by rules (and charts are drawn "
            "locally); only the rest go to the LLM. On: every request goes to the LLM, which "
            "writes analysis code run locally against the dataset (the rule result, if any, is "
            "passed along for context).",
        )
    else:
        prefer_llm = False
        st.caption(
            "Counts, filters, top-N lists, averages, rates, grouped comparisons, charts and drivers "
            "of the target are answered instantly by the rule-based engine, computed straight from "
            "the CSV. Free-form requests (custom charts, new columns, predictions for a specific "
            "row) need an LLM: set the LLM environment variables (see README) and restart the app. "
            "Until then you'll get a list of supported requests instead."
        )

    examples = example_questions(profile, result.task)
    clicked_example: str | None = None
    if examples:
        st.markdown("**Try one of these:**")
        columns = st.columns(len(examples))
        for column, example in zip(columns, examples):
            with column:
                if st.button(example, key=f"ask_example::{signature}::{example}", width="stretch"):
                    clicked_example = example

    with st.form(key=f"ask_form::{signature}", clear_on_submit=True, border=False):
        question = st.text_input(
            "Your question",
            key=f"ask_input::{signature}",
            placeholder="e.g. Plot the churn rate by contract_type, or: Show the top 10 rows by monthly_charges",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    pending: list[str] = []
    if clicked_example:
        pending.append(clicked_example)
    if submitted and question and question.strip():
        pending.append(question.strip())

    for asked in pending:
        earlier = list(history)
        with st.spinner("Asking DataPilot…"):
            try:
                answer = ask(
                    df,
                    profile,
                    asked,
                    modeling=modeling,
                    target=target,
                    llm=cfg,
                    prefer_llm=prefer_llm,
                    history=earlier,
                )
            except Exception as exc:  # noqa: BLE001 - never crash the page
                answer = QAAnswer(
                    question=asked,
                    answer=f"Sorry, something went wrong while answering that: {str(exc)[:200]}",
                    kind="help",
                )
        history.append(answer)

    if not history:
        st.info("No questions yet. Type one above or pick a suggestion.")
    for item in history:
        with st.chat_message("user"):
            st.markdown(item.question)
        with st.chat_message("assistant", avatar="🧭"):
            st.markdown(item.answer)
            for index, png in enumerate(item.charts or []):
                st.image(
                    io.BytesIO(png),
                    caption=f"Chart {index + 1} of {len(item.charts)}",
                    width="stretch",
                )
            if item.table:
                st.dataframe(pd.DataFrame(item.table), hide_index=True, width="stretch")
            if item.code:
                with st.expander("Generated code (run locally by DataPilot)"):
                    st.code(item.code, language="python")
            if item.source == "llm" and item.code:
                st.caption(
                    f"Generated by `{item.model}`: the LLM wrote Python code and DataPilot ran it "
                    "locally on the dataset in a restricted sandbox to produce the output above. "
                    "LLM-written code can be wrong — check the numbers."
                )
            elif item.source == "llm":
                st.caption(
                    f"Answered by `{item.model}` (LLM). LLM text can be wrong — check the numbers."
                )
            elif item.charts:
                st.caption(
                    "Computed and charted locally by the rule-based engine (no LLM used)."
                )
            else:
                st.caption("Answered instantly by the rule-based engine (no LLM used).")
            if item.note:
                st.caption(item.note)

    if history:
        if st.button("Clear conversation", key=f"ask_clear::{signature}"):
            st.session_state[history_key] = []
            st.rerun()


def _render_results(
    result: AnalysisResult,
    df: pd.DataFrame,
    dataset_name: str,
    signature: str,
    current_target_choice: str,
    saved_target_choice: str | None,
    cfg: LLMConfig | None,
) -> None:
    if saved_target_choice is not None and current_target_choice != saved_target_choice:
        st.info(
            "The target selection in the sidebar changed — press **Analyze dataset** to refresh these results."
        )

    _render_header(result, dataset_name)
    tab_overview, tab_profile, tab_models, tab_ask, tab_report = st.tabs(
        ["📊 Overview", "🧾 Data profile", "🧪 Models", "💬 Ask DataPilot", "✨ AI report"]
    )
    with tab_overview:
        _render_overview(result, df)
    with tab_profile:
        _render_profile_tab(result, df, signature)
    with tab_models:
        _render_models_tab(result)
    with tab_ask:
        _render_ask_tab(result, df, signature, cfg)
    with tab_report:
        _render_report_tab(result, dataset_name, signature, cfg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="DataPilot — Data Science Copilot",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    state = _sidebar()
    df: pd.DataFrame | None = state["df"]
    dataset_name: str | None = state["dataset_name"]
    signature: str | None = state["signature"]
    cfg: LLMConfig | None = state["cfg"]

    if state["clicked"] and df is not None and signature is not None and dataset_name is not None:
        st.session_state.pop("llm_override", None)
        with st.spinner(f"Analysing **{dataset_name}** — profiling, training and comparing models…"):
            try:
                result = analyze_dataframe(
                    df,
                    target=state["target_choice"],
                    llm=cfg if state["use_llm"] else None,
                    use_llm=False,
                )
            except Exception as exc:  # noqa: BLE001 - show friendly message in the UI
                st.session_state["current_result"] = None
                st.session_state["analysis_error"] = str(exc)
            else:
                st.session_state["current_result"] = {
                    "sig": signature,
                    "dataset": dataset_name,
                    "result": result,
                    "target_choice": state["target_choice"],
                }
                st.session_state["analysis_error"] = None

    analysis_error = st.session_state.get("analysis_error")
    current = st.session_state.get("current_result")
    if current and signature is not None and current.get("sig") == signature and df is not None:
        _render_results(
            current["result"],
            df,
            dataset_name or "dataset",
            signature,
            state["target_choice"],
            current.get("target_choice"),
            cfg,
        )
    else:
        _render_landing(df is not None, analysis_error)


if __name__ == "__main__":
    main()
