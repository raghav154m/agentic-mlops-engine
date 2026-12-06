"""Datasets for the benchmark, saved as CSV files the engine can read.

Three sources:
- ``sklearn``: bundled with scikit-learn, no download needed
- ``openml``: classic public tables from openml.org, downloaded once and cached
- ``local``: the sample datasets in data/

Large tables are capped at ``max_rows`` rows (stratified for classification) so a
full benchmark run stays within minutes per dataset and within free LLM limits.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "benchmark" / "data"
DEFAULT_MAX_ROWS = 3000
SEED = 42


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source: str                    # "sklearn" | "openml" | "local"
    task: str                      # what we expect: "classification" | "regression"
    ref: str = ""                  # sklearn loader name, OpenML data id, or local file name
    target: Optional[str] = None   # only needed for local files
    note: str = ""
    # Columns that give the answer away. The reference pipeline drops them so the comparison is
    # fair, and the benchmark checks whether the agent's strategy dropped them too.
    leaky_columns: tuple[str, ...] = ()


DATASETS = [
    # Bundled with scikit-learn
    DatasetSpec("iris", "sklearn", "classification", "load_iris", note="3 classes, tiny"),
    DatasetSpec("wine", "sklearn", "classification", "load_wine", note="3 classes"),
    DatasetSpec("breast_cancer", "sklearn", "classification", "load_breast_cancer", note="30 numeric features"),
    DatasetSpec("diabetes_progression", "sklearn", "regression", "load_diabetes", note="small, noisy"),
    # OpenML (ids checked against openml.org; target = the dataset's default target)
    DatasetSpec("titanic", "openml", "classification", "40945", note="leaky columns (boat, body), free text",
                leaky_columns=("boat", "body")),
    DatasetSpec("credit_g", "openml", "classification", "31", note="credit risk, many categoricals"),
    DatasetSpec("pima_diabetes", "openml", "classification", "37", note="zeros used as missing values"),
    DatasetSpec("blood_transfusion", "openml", "classification", "1464", note="imbalanced"),
    DatasetSpec("adult", "openml", "classification", "1590", note="income; capped at 3,000 rows"),
    DatasetSpec("bank_marketing", "openml", "classification", "1461", note="12% positives; capped"),
    DatasetSpec("kc1", "openml", "classification", "1067", note="software defects, imbalanced"),
    DatasetSpec("house_prices", "openml", "regression", "42165", note="80 columns, many missing"),
    DatasetSpec("abalone", "openml", "regression", "183", note="integer target (rings)"),
    DatasetSpec("cpu_act", "openml", "regression", "197", note="capped at 3,000 rows"),
    # The repo's own messy samples
    DatasetSpec("sample_churn", "local", "classification", "sample_dataset.csv", target="churn"),
    DatasetSpec("sample_house_prices", "local", "regression", "sample_regression.csv", target="price_lakhs"),
]
BY_NAME = {spec.name: spec for spec in DATASETS}


def _from_sklearn(spec: DatasetSpec) -> tuple[pd.DataFrame, str]:
    import sklearn.datasets

    bunch = getattr(sklearn.datasets, spec.ref)(as_frame=True)
    df = bunch.frame.copy()
    target = "target"
    if spec.task == "classification" and hasattr(bunch, "target_names"):
        # Readable labels ("setosa") instead of 0/1/2.
        df[target] = df[target].map(dict(enumerate(bunch.target_names)))
    return df, target


def _from_openml(spec: DatasetSpec) -> tuple[pd.DataFrame, str]:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=int(spec.ref), as_frame=True, parser="auto")
    df = bunch.frame.copy()
    target = bunch.target.name if hasattr(bunch.target, "name") else bunch.target_names[0]
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(object)
    return df, target


def _from_local(spec: DatasetSpec) -> tuple[pd.DataFrame, str]:
    return pd.read_csv(ROOT / "data" / spec.ref), spec.target


def cap_rows(df: pd.DataFrame, target: str, task: str, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    if task == "classification":
        frac = max_rows / len(df)
        sampled = df.groupby(target, group_keys=False).sample(frac=frac, random_state=SEED)
    else:
        sampled = df.sample(n=max_rows, random_state=SEED)
    return sampled.sort_index().reset_index(drop=True)


def prepare(spec: DatasetSpec, max_rows: int = DEFAULT_MAX_ROWS, cache_dir: Optional[Path] = None) -> tuple[Path, str]:
    """Return (csv_path, target_column), downloading and caching the data if needed."""
    cache_dir = Path(cache_dir or CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{spec.name}.csv"
    target_file = cache_dir / f"{spec.name}.target"
    if path.exists() and target_file.exists():
        return path, target_file.read_text().strip()

    loader = {"sklearn": _from_sklearn, "openml": _from_openml, "local": _from_local}[spec.source]
    df, target = loader(spec)
    df = df.dropna(subset=[target])
    df = cap_rows(df, target, spec.task, max_rows)
    df.to_csv(path, index=False)
    target_file.write_text(target)
    return path, target
