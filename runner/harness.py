"""Fixed evaluation harness.

This file is copied into every run folder as ``evaluate.py`` and executed in the
sandbox next to the generated ``pipeline.py``. The LLM only writes
``pipeline.py``, which must define:

    load_data()      -> (X, y)        features and target, identifiers removed
    build_pipeline() -> estimator     an unfitted scikit-learn estimator/Pipeline

Everything that decides whether a run is good happens here, in code the LLM
cannot change: cross-validation, a baseline model scored the same way, the
metrics, and saving the fitted model. So reported metrics are always computed
the same, leakage-free way.

Usage (from inside the run folder): python evaluate.py --problem-type classification
"""
import argparse
import importlib
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

PRIMARY_METRIC = {"classification": "balanced_accuracy", "regression": "r2"}
SCORING = {
    "classification": {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"},
    "regression": {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
}
# The model must beat the baseline's primary metric by at least this much.
MIN_IMPROVEMENT = 0.01
MAX_FOLDS = 5
RANDOM_STATE = 42


def fail(message: str) -> None:
    # SystemExit with a string prints it to stderr and exits with code 1,
    # so the debugger agent sees exactly what broke the contract.
    raise SystemExit(f"HarnessError: {message}")


def load_contract():
    sys.path.insert(0, ".")
    pipeline = importlib.import_module("pipeline")
    for name in ("load_data", "build_pipeline"):
        if not callable(getattr(pipeline, name, None)):
            fail(f"pipeline.py must define a function named {name}().")
    return pipeline


def get_data(pipeline):
    data = pipeline.load_data()
    if not (isinstance(data, tuple) and len(data) == 2):
        fail("load_data() must return a tuple (X, y).")
    X, y = data
    if not isinstance(X, pd.DataFrame):
        fail(f"load_data() must return X as a pandas DataFrame, got {type(X).__name__}.")
    y = pd.Series(np.asarray(y).ravel(), index=X.index) if not isinstance(y, pd.Series) else y
    if len(X) != len(y):
        fail(f"X has {len(X)} rows but y has {len(y)}.")

    keep = y.notna()
    X, y = X.loc[keep], y.loc[keep]
    if len(X) < 10:
        fail(f"Only {len(X)} rows with a non-missing target; need at least 10.")
    return X, y


def make_cv(problem_type: str, y: pd.Series):
    if problem_type == "classification":
        smallest_class = int(y.value_counts().min())
        if smallest_class < 2:
            fail("A target class has fewer than 2 rows, so cross-validation is impossible.")
        return StratifiedKFold(n_splits=min(MAX_FOLDS, smallest_class), shuffle=True, random_state=RANDOM_STATE)
    return KFold(n_splits=min(MAX_FOLDS, len(y) // 2), shuffle=True, random_state=RANDOM_STATE)


def summarize(cv_results: dict, scoring: dict) -> dict:
    summary = {}
    for name, scorer in scoring.items():
        mean = float(np.mean(cv_results[f"test_{name}"]))
        summary[name] = round(-mean if scorer.startswith("neg_") else mean, 4)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem-type", choices=list(PRIMARY_METRIC), required=True)
    problem_type = parser.parse_args().problem_type
    warnings.filterwarnings("ignore")

    pipeline = load_contract()
    X, y = get_data(pipeline)

    model = pipeline.build_pipeline()
    if not hasattr(model, "fit"):
        fail(f"build_pipeline() must return an unfitted scikit-learn estimator, got {type(model).__name__}.")
    if problem_type == "classification" and is_regressor(model):
        fail("This is a classification task but build_pipeline() returned a regressor.")
    if problem_type == "regression" and is_classifier(model):
        fail("This is a regression task but build_pipeline() returned a classifier.")

    scoring = dict(SCORING[problem_type])
    if problem_type == "classification" and y.nunique() == 2 and hasattr(model, "predict_proba"):
        scoring["roc_auc"] = "roc_auc"

    cv = make_cv(problem_type, y)
    baseline = DummyClassifier(strategy="most_frequent") if problem_type == "classification" else DummyRegressor()

    model_scores = summarize(cross_validate(model, X, y, cv=cv, scoring=scoring, error_score="raise"), scoring)
    baseline_scores = summarize(cross_validate(baseline, X, y, cv=cv, scoring=scoring, error_score="raise"), scoring)

    primary = PRIMARY_METRIC[problem_type]
    beats_baseline = model_scores[primary] >= baseline_scores[primary] + MIN_IMPROVEMENT

    model.fit(X, y)
    joblib.dump(model, "model.joblib")

    final_step = model.steps[-1][1] if hasattr(model, "steps") else model
    metrics = {
        "problem_type": problem_type,
        "primary_metric": primary,
        "model": model_scores,
        "baseline": baseline_scores,
        "beats_baseline": bool(beats_baseline),
        "estimator": type(final_step).__name__,
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "cv_folds": int(cv.get_n_splits()),
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Estimator: {metrics['estimator']}  |  {cv.get_n_splits()}-fold CV on {len(X)} rows")
    for name in scoring:
        print(f"  {name:<18} model={model_scores[name]:<8} baseline={baseline_scores[name]}")
    verdict = "beats" if beats_baseline else "does NOT beat"
    print(f"Model {verdict} the baseline on {primary}.")


if __name__ == "__main__":
    main()
