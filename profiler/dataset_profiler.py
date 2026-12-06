"""Deterministic dataset profiling: everything here is plain pandas, no LLM."""
from typing import Optional

import pandas as pd

ID_NAMES = {"id", "name", "email", "student_id", "user_id", "customer_id"}

# An integer target with at most this many distinct values is treated as classes.
MAX_CLASSES_FOR_INTEGER_TARGET = 20


def looks_like_identifier(name: str, series: pd.Series, total_rows: int) -> bool:
    """Guess whether a column is a row identifier that must not be used as a feature.

    A column counts as an ID if its name says so, or if it is an integer or
    text column with a different value in every row. Float columns are never
    flagged on uniqueness alone: continuous measurements (prices, incomes) are
    naturally unique and are real features.
    """
    col = str(name).lower()
    if col in ID_NAMES or col.endswith("_id"):
        return True
    all_unique = total_rows > 5 and series.nunique(dropna=True) == total_rows
    is_int_or_text = pd.api.types.is_integer_dtype(series) or not pd.api.types.is_numeric_dtype(series)
    return bool(all_unique and is_int_or_text)


def infer_problem_type(target: pd.Series) -> str:
    """Classification for text, boolean or low-cardinality integer targets; regression otherwise."""
    values = target.dropna()
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    is_whole_numbers = pd.api.types.is_integer_dtype(values) or bool((values % 1 == 0).all())
    if is_whole_numbers and values.nunique() <= MAX_CLASSES_FOR_INTEGER_TARGET:
        return "classification"
    return "regression"


class DatasetProfiler:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = pd.read_csv(file_path)

    def generate_profile(self, target_column: Optional[str] = None) -> dict:
        total_rows = len(self.df)
        profile = {
            "dataset_shape": {"rows": total_rows, "columns": len(self.df.columns)},
            "columns": {},
        }

        for col in self.df.columns:
            series = self.df[col]
            null_count = int(series.isnull().sum())
            col_info = {
                "inferred_type": str(series.dtype),
                "unique_values": int(series.nunique(dropna=True)),
                "null_count": null_count,
                "null_percentage": round(null_count / total_rows * 100, 2) if total_rows else 0,
                "is_identifier": looks_like_identifier(col, series, total_rows) and col != target_column,
            }

            non_null = series.dropna()
            if pd.api.types.is_numeric_dtype(series) and not non_null.empty:
                col_info.update({
                    "mean": float(non_null.mean()),
                    "std": float(non_null.std()) if len(non_null) > 1 else 0.0,
                    "min": float(non_null.min()),
                    "max": float(non_null.max()),
                    "skewness": round(float(non_null.skew()), 3) if len(non_null) > 2 else 0.0,
                })
            elif not pd.api.types.is_numeric_dtype(series):
                col_info["sample_values"] = series.astype(str).value_counts().head(5).to_dict()

            profile["columns"][col] = col_info

        if target_column is not None:
            profile["target"] = self.profile_target(target_column)
        return profile

    def profile_target(self, target_column: str) -> dict:
        if target_column not in self.df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. Columns: {list(self.df.columns)}"
            )
        target = self.df[target_column]
        info = {
            "column": target_column,
            "problem_type": infer_problem_type(target),
            "missing": int(target.isnull().sum()),
        }
        if info["problem_type"] == "classification":
            counts = target.value_counts(dropna=True)
            info["class_distribution"] = {str(k): int(v) for k, v in counts.items()}
            info["minority_class_share"] = round(float(counts.min() / counts.sum()), 3)
        return info
