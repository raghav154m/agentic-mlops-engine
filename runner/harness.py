"""Fixed evaluation harness.

This file is copied into every run folder as ``evaluate.py`` and executed in the
sandbox next to the generated ``pipeline.py`` and ``candidates.json``.

The LLM writes only ``pipeline.py``, which defines one function:

    load_data(dataset_path) -> (X, y)    cleaned features and target, identifiers removed

``candidates.json`` (written from the strategy) holds the dataset path, the
preprocessing choices and the candidate models. Everything else is built here
from those choices, in code the LLM cannot change: the preprocessor, the
models, cross-validation, a baseline scored the same way, the metrics, and
saving the fitted model. So results are always computed the same,
leakage-free way, and the LLM can't get the scikit-learn plumbing wrong.

Usage (from inside the run folder): python evaluate.py --problem-type classification
"""
import argparse
import importlib
import inspect
import json
import sys
import time
import warnings
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

PRIMARY_METRIC = {"classification": "balanced_accuracy", "regression": "r2"}
SCORING = {
    "classification": {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro"},
    "regression": {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"},
}
# To count as beating the baseline, the model's average gain on the primary
# metric must exceed both this floor and the fold-to-fold spread of that gain.
MIN_IMPROVEMENT = 0.01
INNER_FOLDS = 3
MAX_FOLDS = 5
RANDOM_STATE = 42

DEFAULT_PREPROCESSING = {"numeric_imputation": "median", "numeric_scaling": "standard",
                         "categorical_encoding": "onehot"}


def make_models(n_jobs: int) -> dict:
    """Every model the strategy may choose, with fixed settings. Imbalanced classes are
    handled with class_weight="balanced" wherever the model supports it."""
    return {
        "classification": {
            "LogisticRegression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
            "RandomForestClassifier": lambda: RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced", n_jobs=n_jobs,
                random_state=RANDOM_STATE),
            "ExtraTreesClassifier": lambda: ExtraTreesClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced", n_jobs=n_jobs,
                random_state=RANDOM_STATE),
            "HistGradientBoostingClassifier": lambda: HistGradientBoostingClassifier(
                class_weight="balanced", random_state=RANDOM_STATE),
        },
        "regression": {
            "Ridge": lambda: Ridge(),
            "RandomForestRegressor": lambda: RandomForestRegressor(
                n_estimators=200, min_samples_leaf=2, n_jobs=n_jobs, random_state=RANDOM_STATE),
            "ExtraTreesRegressor": lambda: ExtraTreesRegressor(
                n_estimators=200, min_samples_leaf=2, n_jobs=n_jobs, random_state=RANDOM_STATE),
            "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        },
    }


MODELS = make_models(n_jobs=1)


def fail(message: str) -> None:
    # SystemExit with a string prints it to stderr and exits with code 1,
    # so the debugger agent sees exactly what broke the contract.
    raise SystemExit(f"HarnessError: {message}")


def load_contract():
    sys.path.insert(0, ".")
    pipeline = importlib.import_module("pipeline")
    if not callable(getattr(pipeline, "load_data", None)):
        fail("pipeline.py must define a function named load_data(dataset_path).")
    if len(inspect.signature(pipeline.load_data).parameters) != 1:
        fail("load_data must take exactly one argument, dataset_path, and read it with pd.read_csv(dataset_path).")
    return pipeline


def get_data(pipeline, dataset_path: str):
    data = pipeline.load_data(dataset_path)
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


def load_config(problem_type: str) -> tuple[list[str], str, dict]:
    try:
        with open("candidates.json", encoding="utf-8") as f:
            config = json.load(f)
        names, dataset_path = config["candidates"], config["dataset_path"]
        preprocessing = {**DEFAULT_PREPROCESSING, **config.get("preprocessing", {})}
    except (OSError, ValueError, KeyError) as e:
        fail(f"candidates.json is missing or invalid ({e}).")
    unknown = [n for n in names if n not in MODELS[problem_type]]
    if unknown or not names:
        fail(f"Unknown {problem_type} models in candidates.json: {unknown}. Allowed: {list(MODELS[problem_type])}.")
    return names, dataset_path, preprocessing


def build_preprocessor(choices: dict) -> ColumnTransformer:
    """The preprocessing the strategy chose, built the same way every time."""
    imputation = choices["numeric_imputation"]
    if imputation not in ("median", "mean"):
        fail(f"Unknown numeric_imputation {imputation!r}.")
    scalers = {"standard": StandardScaler(), "robust": RobustScaler(), "none": "passthrough"}
    encoders = {
        "onehot": OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False),
        "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    }
    if choices["numeric_scaling"] not in scalers or choices["categorical_encoding"] not in encoders:
        fail(f"Unknown preprocessing choices: {choices}.")
    numeric = Pipeline([("impute", SimpleImputer(strategy=imputation)), ("scale", scalers[choices["numeric_scaling"]])])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", encoders[choices["categorical_encoding"]]),
    ])
    return ColumnTransformer(
        [("num", numeric, make_column_selector(dtype_include=np.number)),
         ("cat", categorical, make_column_selector(dtype_exclude=np.number))],
        sparse_threshold=0,  # dense output: some models (HistGradientBoosting) need it
    )


def as_text_categories(X: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns as strings, so a column mixing numbers and text can be encoded."""
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].map(lambda v: v if pd.isna(v) else str(v))
    return X


def make_cv(problem_type: str, y: pd.Series, max_folds: int = MAX_FOLDS):
    if problem_type == "classification":
        smallest_class = int(y.value_counts().min())
        if smallest_class < 2:
            fail("A target class has fewer than 2 rows, so cross-validation is impossible.")
        return StratifiedKFold(n_splits=min(max_folds, smallest_class), shuffle=True, random_state=RANDOM_STATE)
    return KFold(n_splits=min(max_folds, len(y) // 2), shuffle=True, random_state=RANDOM_STATE)


def build(problem_type: str, name: str, preprocessor) -> Pipeline:
    return Pipeline([("preprocess", clone(preprocessor)), ("model", MODELS[problem_type][name]())])


def select_best(problem_type, candidates, preprocessor, X, y, cv, scoring, primary, timings):
    """Cross-validate every candidate on the given data; return (best name, scores per candidate)."""
    scores = {}
    for name in candidates:
        started = time.time()
        scores[name] = summarize(cross_validate(build(problem_type, name, preprocessor), X, y, cv=cv,
                                                scoring=scoring, error_score="raise"), scoring)
        timings[name] = timings.get(name, 0.0) + time.time() - started
    return max(candidates, key=lambda n: scores[n][primary]), scores


def score_on(estimator, X, y, scoring: dict) -> dict:
    out = {}
    for name, scorer in scoring.items():
        value = get_scorer(scorer)(estimator, X, y)
        out[name] = -value if scorer.startswith("neg_") else value
    return out


def nested_evaluation(problem_type, candidates, preprocessor, X, y, scoring, primary, timings):
    """Honest estimate of "pick the best candidate, then use it".

    Choosing the best of several models on the same folds used to score it
    flatters the winner: on pure noise, one candidate usually looks better than
    the baseline by luck. So in each outer fold the winner is chosen with an
    inner cross-validation on that fold's training rows only, then scored on
    rows it never saw. The baseline is scored on the same outer folds.

    Returns the outer CV, per-fold scores for model and baseline, the pick in
    each fold, and each candidate's inner-CV scores averaged over the folds.
    """
    outer = make_cv(problem_type, y)
    model_folds, baseline_folds, picks, inner_scores = [], [], [], []
    for train, test in outer.split(X, y):
        X_tr, y_tr, X_te, y_te = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]
        if len(candidates) == 1:
            pick = candidates[0]  # nothing to choose, so no inner CV needed
        else:
            inner = make_cv(problem_type, y_tr, max_folds=INNER_FOLDS)
            pick, scores = select_best(problem_type, candidates, preprocessor, X_tr, y_tr, inner, scoring, primary,
                                       timings)
            inner_scores.append(scores)
        picks.append(pick)
        started = time.time()
        model_folds.append(score_on(build(problem_type, pick, preprocessor).fit(X_tr, y_tr), X_te, y_te, scoring))
        timings[pick] = timings.get(pick, 0.0) + time.time() - started
        baseline = DummyClassifier(strategy="most_frequent") if problem_type == "classification" else DummyRegressor()
        baseline_folds.append(score_on(baseline.fit(X_tr, y_tr), X_te, y_te, scoring))

    averaged = {
        name: {m: round(float(np.mean([fold[name][m] for fold in inner_scores])), 4) for m in scoring}
        for name in candidates
    } if inner_scores else {}
    return outer, model_folds, baseline_folds, picks, averaged


def final_choice(picks: list[str], averaged: dict, primary: str) -> str:
    """The candidate picked in most outer folds; ties go to the better average inner score."""
    counts = Counter(picks)
    return max(counts, key=lambda n: (counts[n], averaged.get(n, {}).get(primary, 0.0)))


def fold_scores(cv_results: dict, metric: str, scorer: str) -> np.ndarray:
    scores = np.asarray(cv_results[f"test_{metric}"], dtype=float)
    return -scores if scorer.startswith("neg_") else scores


def summarize(cv_results: dict, scoring: dict) -> dict:
    summary = {}
    for name, scorer in scoring.items():
        mean = float(np.mean(cv_results[f"test_{name}"]))
        summary[name] = round(-mean if scorer.startswith("neg_") else mean, 4)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem-type", choices=list(PRIMARY_METRIC), required=True)
    parser.add_argument("--n-jobs", type=int, default=1, help="CPU cores to use")
    args = parser.parse_args()
    problem_type = args.problem_type
    warnings.filterwarnings("ignore")
    global MODELS
    MODELS = make_models(n_jobs=args.n_jobs)
    started = time.time()

    pipeline = load_contract()
    candidates, dataset_path, preprocessing = load_config(problem_type)
    X, y = get_data(pipeline, dataset_path)
    X = as_text_categories(X)
    preprocessor = build_preprocessor(preprocessing)

    scoring = dict(SCORING[problem_type])
    if problem_type == "classification" and y.nunique() == 2:
        scoring["roc_auc"] = "roc_auc"
    primary = PRIMARY_METRIC[problem_type]
    timings: dict[str, float] = {}

    # Numerical libraries otherwise start one thread per host core, even inside a
    # container limited to fewer CPUs, and the threads fight over them.
    with threadpool_limits(limits=args.n_jobs):
        # 1. Honest performance of "choose the best candidate" (nested CV).
        outer, model_folds, baseline_folds, picks, averaged = nested_evaluation(
            problem_type, candidates, preprocessor, X, y, scoring, primary, timings)
        # 2. The final model: the candidate chosen in most folds, refitted on all rows.
        best = final_choice(picks, averaged, primary)
        final_model = build(problem_type, best, preprocessor).fit(X, y)
    joblib.dump(final_model, "model.joblib")

    model_scores = {m: round(float(np.mean([f[m] for f in model_folds])), 4) for m in scoring}
    baseline_scores = {m: round(float(np.mean([f[m] for f in baseline_folds])), 4) for m in scoring}
    gains = np.array([mf[primary] - bf[primary] for mf, bf in zip(model_folds, baseline_folds)])
    gain, gain_spread = float(gains.mean()), float(gains.std(ddof=1))
    beats_baseline = gain > max(MIN_IMPROVEMENT, gain_spread)

    for name in candidates:
        score = averaged.get(name, model_scores if name == best else {}).get(primary, "-")
        print(f"  candidate {name:<32} {primary}={score}  "
              f"picked in {picks.count(name)}/{len(picks)} folds  ({timings.get(name, 0):.0f}s)")

    metrics = {
        "problem_type": problem_type,
        "primary_metric": primary,
        "estimator": best,
        "model": model_scores,
        "baseline": baseline_scores,
        "beats_baseline": bool(beats_baseline),
        "gain_over_baseline": round(gain, 4),
        "gain_spread_across_folds": round(gain_spread, 4),
        "candidates": averaged or {best: model_scores},
        "picks_per_outer_fold": picks,
        "preprocessing": preprocessing,
        "seconds": {"total": round(time.time() - started, 1),
                    **{name: round(t, 1) for name, t in timings.items()}},
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "cv_folds": int(outer.get_n_splits()),
        "evaluation": "nested cross-validation (model chosen inside each outer fold)",
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Selected: {best}  |  nested {outer.get_n_splits()}-fold CV on {len(X)} rows "
          f"in {metrics['seconds']['total']:.0f}s (honest scores below)")
    for name in scoring:
        print(f"  {name:<18} model={model_scores[name]:<8} baseline={baseline_scores[name]}")
    verdict = "beats" if beats_baseline else "does NOT beat"
    print(f"Model {verdict} the baseline on {primary} "
          f"(gain {gain:+.4f}, varies by {gain_spread:.4f} across folds).")


if __name__ == "__main__":
    main()
