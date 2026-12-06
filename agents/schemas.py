"""The strategy the LLM must produce, as a validated Pydantic model.

Every field maps to a concrete decision in the generated code or the
evaluation harness, so the strategy actually drives what gets built.
"""
from typing import Literal

from pydantic import BaseModel, Field

# The harness builds these itself (runner/harness.py), so names must match exactly.
CLASSIFIERS = (
    "LogisticRegression",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "HistGradientBoostingClassifier",
)
REGRESSORS = (
    "Ridge",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "HistGradientBoostingRegressor",
)
MODELS_BY_PROBLEM = {"classification": CLASSIFIERS, "regression": REGRESSORS}


class FeatureStep(BaseModel):
    name: str = Field(description="Name of the new column, e.g. 'charges_per_month'")
    columns: list[str] = Field(
        default_factory=list, description="Columns the step uses: dataset columns or columns from earlier steps")
    description: str = Field(description="What the step computes, row by row")


class CandidateModel(BaseModel):
    algorithm: Literal[CLASSIFIERS + REGRESSORS]
    reason: str = Field(description="Why this model suits this dataset, in one sentence")


class Strategy(BaseModel):
    columns_to_drop: list[str] = Field(
        default_factory=list,
        description="Columns to remove besides the target and identifiers (leaky or useless columns)",
    )
    text_number_columns: list[str] = Field(
        default_factory=list,
        description="Text columns that hold numbers, like '15%' or '1,200', to convert to numeric",
    )
    numeric_imputation: Literal["median", "mean"]
    numeric_scaling: Literal["standard", "robust", "none"]
    categorical_encoding: Literal["onehot", "ordinal"]
    feature_engineering: list[FeatureStep] = Field(
        default_factory=list, description="Row-wise derived features; leave empty if none are clearly useful"
    )
    candidate_models: list[CandidateModel] = Field(
        min_length=2, max_length=3, description="2 or 3 different models to compare with cross-validation"
    )
    rationale: str = Field(description="Two or three sentences explaining the plan")


def validate_strategy(strategy: Strategy, profile: dict, problem_type: str, target_column: str) -> list[str]:
    """Checks the schema cannot express: column names exist, models fit the task. Returns problems found."""
    columns = set(profile.get("columns", {}))
    problems = []

    for field in ("columns_to_drop", "text_number_columns"):
        for col in getattr(strategy, field):
            if col not in columns:
                problems.append(f"{field} names '{col}', which is not a column in the dataset.")
            elif col == target_column:
                problems.append(f"{field} must not include the target column '{target_column}'.")
    # A feature step may build on columns created by earlier steps (e.g. family_size, then fare_per_person).
    available = set(columns)
    for step in strategy.feature_engineering:
        for col in step.columns:
            if col == target_column:
                problems.append(f"Feature step '{step.name}' uses the target column; that would leak the answer.")
            elif col not in available:
                problems.append(f"Feature step '{step.name}' uses '{col}', which is neither a dataset column "
                                f"nor created by an earlier feature step.")
        available.add(step.name)

    allowed = MODELS_BY_PROBLEM[problem_type]
    names = [c.algorithm for c in strategy.candidate_models]
    for name in names:
        if name not in allowed:
            problems.append(f"{name} cannot be used for {problem_type}. Choose from: {', '.join(allowed)}.")
    if len(set(names)) != len(names):
        problems.append("candidate_models must all be different algorithms.")
    return problems


def drop_invalid_optional_parts(strategy: Strategy, profile: dict, target_column: str) -> tuple[Strategy, list[str]]:
    """Remove the optional parts of a plan that refer to columns that don't exist.

    Feature steps and the drop/convert lists are refinements: a plan without a
    broken feature is still a good plan. Returns the repaired plan and a note for
    each part removed. Model problems are not touched; those still fail the run.
    """
    columns = set(profile.get("columns", {}))
    removed = []
    kept_lists = {}
    for field in ("columns_to_drop", "text_number_columns"):
        kept_lists[field] = []
        for col in getattr(strategy, field):
            if col in columns and col != target_column:
                kept_lists[field].append(col)
            else:
                removed.append(f"Ignored '{col}' in {field}: not a usable column.")

    available, steps = set(columns), []
    for step in strategy.feature_engineering:
        bad = [c for c in step.columns if c not in available or c == target_column]
        if bad:
            removed.append(f"Skipped feature '{step.name}': it uses {', '.join(map(repr, bad))}, "
                           f"which is not an available column.")
            continue
        steps.append(step)
        available.add(step.name)

    repaired = strategy.model_copy(update={**kept_lists, "feature_engineering": steps})
    return repaired, removed
