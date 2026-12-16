"""Model training, comparison and explanation for tabular ML tasks."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .profiling import DatasetProfile

RANDOM_STATE = 42
MAX_MODEL_ROWS = 20_000
MAX_CATEGORIES = 40
TEST_SIZE = 0.2


def _round(value: Any, digits: int = 4) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


@dataclass
class ModelResult:
    name: str
    cv_mean: float | None = None
    cv_std: float | None = None
    test_metrics: dict[str, float] = field(default_factory=dict)
    train_score: float | None = None
    seconds: float = 0.0
    importances: list[dict[str, Any]] = field(default_factory=list)
    confusion: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelingResult:
    task_type: str  # "classification" | "regression"
    target: str
    metric: str
    metric_label: str
    higher_is_better: bool
    models: list[ModelResult]
    best_model: str | None
    classes: list[str] | None
    n_train: int
    n_test: int
    n_features: int
    features: list[str]
    target_summary: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def best(self) -> ModelResult | None:
        return next((m for m in self.models if m.name == self.best_model), None)

    def baseline(self) -> ModelResult | None:
        return next((m for m in self.models if m.name.lower().startswith("baseline")), None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metric_info(task_type: str, n_classes: int) -> tuple[str, str]:
    if task_type == "regression":
        return "r2", "R²"
    if n_classes <= 2:
        return "roc_auc", "ROC-AUC"
    return "f1_macro", "Macro F1"


def _build_preprocessor(numeric: list[str], categorical: list[str], n_rows: int) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        min_freq = 10 if n_rows >= 1000 else (5 if n_rows >= 200 else 1)
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                max_categories=MAX_CATEGORIES,
                                min_frequency=min_freq,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _candidate_models(task_type: str) -> list[tuple[str, Any]]:
    if task_type == "regression":
        return [
            ("Baseline (mean)", DummyRegressor(strategy="mean")),
            ("Ridge Regression", Ridge(alpha=1.0)),
            (
                "Random Forest",
                RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
            ),
            ("Gradient Boosting", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    return [
        ("Baseline (majority class)", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
        ),
        ("Gradient Boosting", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
    ]


def _positive_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray | None:
    """Probability (or decision score) of the positive class for binary tasks."""
    try:
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(features)
            if proba.ndim == 2 and proba.shape[1] == 2:
                return np.asarray(proba[:, 1], dtype=float)
        if hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(features)
            return np.asarray(scores, dtype=float).ravel()
    except Exception:
        return None
    return None


def _classification_metrics(
    pipeline: Pipeline,
    features: pd.DataFrame,
    y_true: pd.Series,
    classes: list[str],
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    pred = np.asarray(pipeline.predict(features)).astype(str)

    metrics["accuracy"] = _round(accuracy_score(y_true, pred))
    if len(classes) <= 2:
        positive = classes[-1]
        metrics["precision"] = _round(
            precision_score(y_true, pred, pos_label=positive, zero_division=0)
        )
        metrics["recall"] = _round(recall_score(y_true, pred, pos_label=positive, zero_division=0))
        metrics["f1"] = _round(f1_score(y_true, pred, pos_label=positive, zero_division=0))
        scores = _positive_scores(pipeline, features)
        if scores is not None and y_true.nunique() == 2:
            try:
                metrics["roc_auc"] = _round(roc_auc_score((y_true == positive).astype(int), scores))
            except ValueError:
                metrics["roc_auc"] = None
    else:
        metrics["f1_macro"] = _round(f1_score(y_true, pred, average="macro", zero_division=0))
        metrics["f1_weighted"] = _round(f1_score(y_true, pred, average="weighted", zero_division=0))
    return metrics


def _regression_metrics(
    pipeline: Pipeline, features: pd.DataFrame, y_true: pd.Series
) -> dict[str, float | None]:
    pred = np.asarray(pipeline.predict(features), dtype=float)
    rmse = math.sqrt(max(0.0, float(mean_squared_error(y_true, pred))))
    return {
        "r2": _round(r2_score(y_true, pred)),
        "mae": _round(mean_absolute_error(y_true, pred)),
        "rmse": _round(rmse),
    }


def _primary_from(metrics: dict[str, float | None], primary: str) -> float | None:
    value = metrics.get(primary)
    return float(value) if value is not None else None


def _extract_importances(
    pipeline: Pipeline, original_features: list[str], task_type: str, n_classes: int
) -> list[dict[str, Any]]:
    """Aggregate per-output-feature importances back onto the original columns."""
    try:
        prep = pipeline.named_steps["prep"]
        model = pipeline.named_steps["model"]
        output_names = [str(n) for n in prep.get_feature_names_out()]
    except Exception:
        return []

    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float).ravel()
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 1:
            values = np.abs(coef)
        elif task_type == "classification" and n_classes > 2:
            values = np.mean(np.abs(coef), axis=0)
        else:
            values = np.abs(coef).ravel()

    if values is None or len(values) != len(output_names):
        return []

    # Map one-hot outputs such as "city_London" back onto the column "city".
    by_length = sorted(original_features, key=len, reverse=True)
    totals: dict[str, float] = {}
    for output_name, value in zip(output_names, values):
        owner = output_name if output_name in original_features else None
        if owner is None:
            for feature in by_length:
                if output_name.startswith(f"{feature}_"):
                    owner = feature
                    break
        if owner is None:
            owner = output_name
        totals[owner] = totals.get(owner, 0.0) + float(value)

    grand_total = sum(totals.values())
    if grand_total <= 0:
        return []

    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:10]
    return [
        {"feature": feature, "importance": round(100.0 * score / grand_total, 1)}
        for feature, score in ranked
    ]


def _permutation_importances(
    pipeline: Pipeline,
    features: pd.DataFrame,
    y_true: pd.Series,
    scoring: str,
) -> list[dict[str, Any]]:
    """Fallback feature importance for models without native importances.

    Used for models such as HistGradientBoosting: shuffle each input column on
    the test set and measure how much the primary metric drops.
    """
    try:
        eval_features, eval_target = features, y_true
        if len(features) > 3000:
            eval_features, _, eval_target, _ = train_test_split(
                features, y_true, train_size=3000, random_state=RANDOM_STATE
            )
        result = permutation_importance(
            pipeline,
            eval_features,
            eval_target,
            scoring=scoring,
            n_repeats=5,
            random_state=RANDOM_STATE,
        )
        values = np.clip(np.asarray(result.importances_mean, dtype=float), 0.0, None)
        total = float(values.sum())
        if total <= 0:
            return []
        ranked = sorted(
            zip([str(column) for column in features.columns], values),
            key=lambda item: item[1],
            reverse=True,
        )[:10]
        return [
            {"feature": feature, "importance": round(float(100.0 * value / total), 1)}
            for feature, value in ranked
        ]
    except Exception:
        return []


def _target_summary(task_type: str, series: pd.Series, classes: list[str] | None) -> dict[str, Any]:
    if task_type == "classification" and classes is not None:
        counts_series = series.astype(str).value_counts()
        total = int(counts_series.sum()) or 1
        counts = {cls: int(counts_series.get(cls, 0)) for cls in classes}
        present = [value for value in counts.values() if value > 0]
        ratio = round(max(present) / min(present), 2) if len(present) >= 2 else None
        return {
            "classes": classes,
            "counts": counts,
            "percentages": {cls: round(100.0 * count / total, 1) for cls, count in counts.items()},
            "imbalance_ratio": ratio,
        }

    numeric = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "mean": _round(numeric.mean()),
        "median": _round(numeric.median()),
        "std": _round(numeric.std()),
        "min": _round(numeric.min()),
        "max": _round(numeric.max()),
        "skew": _round(numeric.skew(), 3),
    }


def train_and_compare(
    df: pd.DataFrame, task_type: str, target: str, profile: DatasetProfile
) -> ModelingResult:
    """Train candidate models for ``target`` and return a ranked comparison."""
    if task_type not in ("classification", "regression"):
        raise ValueError(f"Unsupported task type: {task_type}")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in the dataset.")

    notes: list[str] = []
    if profile.column(target) is None:
        raise ValueError(f"Target column '{target}' is not available in the profile.")

    # Features: numeric + categorical columns, excluding the target and all-empty columns.
    original_features: list[str] = []
    for column in profile.columns:
        if column.name == target or column.role not in ("numeric", "categorical"):
            continue
        if df[column.name].notna().any():
            original_features.append(column.name)

    skipped = [
        c.name for c in profile.columns
        if c.name != target and c.role in ("id", "datetime", "text")
    ]
    if skipped:
        notes.append("Ignored non-feature column(s): " + ", ".join(skipped) + ".")
    if not original_features:
        raise ValueError(
            "No usable feature columns were found. Add numeric or categorical columns to model."
        )

    # Rows with a missing target cannot be used for supervised learning.
    rows = df.loc[df[target].notna()].copy()
    if rows.empty:
        raise ValueError(f"Target column '{target}' has no non-missing values to learn from.")

    total_input_rows = len(rows)
    if task_type == "classification":
        y = rows[target].astype(str)
        classes: list[str] | None = sorted(y.unique().tolist())
        if len(classes) < 2:
            raise ValueError(
                f"Target column '{target}' needs at least two different values to train a classifier."
            )
        if len(classes) > 100:
            raise ValueError(
                f"Target column '{target}' has too many classes ({len(classes)}) for classification."
            )
    else:
        numeric_target = pd.to_numeric(rows[target], errors="coerce")
        finite_mask = np.isfinite(numeric_target.to_numpy(dtype=float, na_value=np.nan))
        rows = rows.loc[finite_mask].copy()
        if len(rows) < 10:
            raise ValueError(
                f"Regression needs at least 10 rows with numeric values in '{target}' "
                f"(found {len(rows)})."
            )
        y = rows[target].astype(float)
        classes = None

    # Cap very large datasets so the interactive analysis stays responsive.
    if len(rows) > MAX_MODEL_ROWS:
        stratify = None
        if task_type == "classification" and y.value_counts().min() >= 2:
            stratify = y
        sampled, _ = train_test_split(
            rows, train_size=MAX_MODEL_ROWS, random_state=RANDOM_STATE, stratify=stratify
        )
        rows = sampled
        y = rows[target].astype(str) if task_type == "classification" else rows[target].astype(float)
        notes.append(
            f"Sampled {MAX_MODEL_ROWS:,} of {total_input_rows:,} usable rows for modelling "
            "to keep training fast."
        )

    # Build the feature frame with clean dtypes for scikit-learn.
    X = pd.DataFrame(index=rows.index)
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    for name in original_features:
        column = profile.column(name)
        assert column is not None
        series = rows[name]
        if column.role == "numeric":
            numeric_values = pd.to_numeric(series, errors="coerce").astype(float)
            X[name] = numeric_values.replace([np.inf, -np.inf], np.nan)
            numeric_features.append(name)
        else:
            # Cast to text while preserving missing values for the imputer.
            X[name] = series.astype(str).mask(series.isna(), np.nan)
            categorical_features.append(name)

    n_total = len(rows)

    # Hold-out split shared by every model so the comparison is fair.
    stratify = None
    if task_type == "classification":
        assert classes is not None
        min_class = int(y.value_counts().min())
        n_test_guess = max(1, int(round(n_total * TEST_SIZE)))
        if min_class >= 2 and n_test_guess >= len(classes) and n_total >= 4:
            stratify = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=stratify
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    if len(X_test) == 0 or len(X_train) == 0:
        raise ValueError("Not enough rows to create a train/test split.")

    n_classes = len(classes) if classes is not None else 0
    primary, metric_label = _metric_info(task_type, n_classes)

    # Cross-validation setup on the training split.
    cv: Any = None
    if task_type == "classification":
        min_class_train = int(y_train.value_counts().min()) if len(y_train) else 0
        n_splits = min(5, min_class_train)
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        else:
            notes.append(
                "Cross-validation skipped: at least one class has fewer than 2 training examples. "
                "Models are ranked by hold-out performance instead."
            )
    else:
        if len(y_train) >= 10:
            cv = KFold(
                n_splits=min(5, len(y_train) // 2), shuffle=True, random_state=RANDOM_STATE
            )
        else:
            notes.append(
                "Cross-validation skipped: too few rows. Models are ranked by hold-out performance instead."
            )

    results: list[ModelResult] = []
    ranking_metric: dict[str, float] = {}
    fitted: dict[str, Pipeline] = {}

    for name, estimator in _candidate_models(task_type):
        result = ModelResult(name=name)
        started = time.perf_counter()
        try:
            prep = _build_preprocessor(numeric_features, categorical_features, n_total)
            pipeline = Pipeline([("prep", prep), ("model", estimator)])

            # Cross-validation on the training split (unless impossible).
            if cv is not None:
                try:
                    scores = cross_val_score(
                        pipeline, X_train, y_train, cv=cv, scoring=primary, error_score=np.nan
                    )
                    finite = scores[np.isfinite(scores)]
                    if len(finite) > 0:
                        result.cv_mean = _round(np.mean(finite))
                        result.cv_std = _round(np.std(finite))
                except Exception:
                    result.cv_mean = None
                    result.cv_std = None

            pipeline.fit(X_train, y_train)
            result.seconds = round(time.perf_counter() - started, 2)

            if task_type == "classification":
                assert classes is not None
                metrics = _classification_metrics(pipeline, X_test, y_test.astype(str), classes)
            else:
                metrics = _regression_metrics(pipeline, X_test, y_test)
            result.test_metrics = {key: value for key, value in metrics.items() if value is not None}

            selection_score = result.cv_mean
            if selection_score is None:
                selection_score = _primary_from(result.test_metrics, primary)
            if selection_score is None:
                raise ValueError(
                    f"could not compute {metric_label} (not enough rows or classes in the test split)"
                )
            ranking_metric[name] = float(selection_score)
            fitted[name] = pipeline
        except Exception as exc:  # noqa: BLE001 - report per-model failures, keep going
            result.seconds = round(time.perf_counter() - started, 2)
            result.error = str(exc)[:300]
        results.append(result)

    successful = [r for r in results if r.error is None and r.name in ranking_metric]
    if not successful:
        details = "; ".join(f"{r.name}: {r.error}" for r in results if r.error)[:500]
        raise ValueError(f"All candidate models failed to train. {details}")

    best_result = max(successful, key=lambda r: ranking_metric[r.name])
    best_pipeline = fitted[best_result.name]

    # Explanations for the winning model (failures here must not break the run).
    try:
        if task_type == "classification":
            assert classes is not None
            train_metrics = _classification_metrics(
                best_pipeline, X_train, y_train.astype(str), classes
            )
            pred_test = np.asarray(best_pipeline.predict(X_test)).astype(str)
            matrix = confusion_matrix(y_test.astype(str), pred_test, labels=classes)
            best_result.confusion = {"labels": classes, "matrix": matrix.astype(int).tolist()}
        else:
            train_metrics = _regression_metrics(best_pipeline, X_train, y_train)
        best_result.train_score = _primary_from(train_metrics, primary)
        best_result.importances = _extract_importances(
            best_pipeline, original_features, task_type, n_classes
        )
        if not best_result.importances:
            best_result.importances = _permutation_importances(
                best_pipeline,
                X_test,
                y_test.astype(str) if task_type == "classification" else y_test,
                primary,
            )
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Could not compute all explanations for the best model: {str(exc)[:150]}")

    # Rank: successful models by score (desc), failed models last.
    def sort_key(result: ModelResult) -> tuple[int, float]:
        if result.error is not None or result.name not in ranking_metric:
            return (1, 0.0)
        return (0, -ranking_metric[result.name])

    results.sort(key=sort_key)

    outcome = ModelingResult(
        task_type=task_type,
        target=target,
        metric=primary,
        metric_label=metric_label,
        higher_is_better=True,
        models=results,
        best_model=best_result.name,
        classes=classes,
        n_train=len(X_train),
        n_test=len(X_test),
        n_features=len(original_features),
        features=original_features,
        target_summary=_target_summary(task_type, rows[target], classes),
        notes=notes,
    )
    # Keep the fitted winning pipeline on the object for in-session predictions
    # (used by Ask DataPilot's generative layer). Not a dataclass field, so it
    # stays out of to_dict()/JSON exports.
    outcome.fitted_pipeline = best_pipeline  # type: ignore[attr-defined]
    return outcome
