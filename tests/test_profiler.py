from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from profiler.dataset_profiler import DatasetProfiler, infer_problem_type, looks_like_identifier

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"


@pytest.fixture(scope="module")
def profile():
    return DatasetProfiler(str(SAMPLE)).generate_profile(target_column="churn")


def test_shape(profile):
    assert profile["dataset_shape"] == {"rows": 400, "columns": 11}


def test_id_column_is_flagged(profile):
    assert profile["columns"]["customer_id"]["is_identifier"] is True
    assert profile["columns"]["contract"]["is_identifier"] is False


def test_missing_values_are_counted(profile):
    age = profile["columns"]["age"]
    assert age["null_count"] == 24
    assert age["null_percentage"] == 6.0


def test_numeric_and_categorical_details(profile):
    tenure = profile["columns"]["tenure_months"]
    assert tenure["min"] >= 1 and tenure["max"] <= 72
    assert "skewness" in tenure
    assert set(profile["columns"]["churn"]["sample_values"]) == {"Yes", "No"}


def test_target_profile(profile):
    target = profile["target"]
    assert target["problem_type"] == "classification"
    assert target["class_distribution"] == {"No": 275, "Yes": 125}
    assert target["minority_class_share"] == 0.312


def test_unique_floats_are_not_identifiers():
    prices = pd.Series(np.random.default_rng(0).uniform(10, 500, 100))
    assert looks_like_identifier("price", prices, 100) is False


def test_unique_integers_and_strings_are_identifiers():
    assert looks_like_identifier("row", pd.Series(range(100)), 100) is True
    assert looks_like_identifier("code", pd.Series([f"A{i}" for i in range(100)]), 100) is True


@pytest.mark.parametrize("values, expected", [
    (["Yes", "No", "Yes"], "classification"),
    ([True, False, True], "classification"),
    ([0, 1, 2, 1, 0], "classification"),
    ([1.0, 2.0, 1.0, 2.0], "classification"),
    (list(range(100)), "regression"),
    ([1.5, 2.25, 3.75], "regression"),
])
def test_problem_type_is_inferred_in_code(values, expected):
    assert infer_problem_type(pd.Series(values)) == expected


def test_unknown_target_gives_a_clear_error():
    with pytest.raises(ValueError, match="not found"):
        DatasetProfiler(str(SAMPLE)).generate_profile(target_column="nope")


def test_regression_sample_is_profiled_as_regression():
    regression = Path(__file__).resolve().parent.parent / "data" / "sample_regression.csv"
    profile = DatasetProfiler(str(regression)).generate_profile(target_column="price_lakhs")
    assert profile["target"]["problem_type"] == "regression"
    assert profile["columns"]["listing_id"]["is_identifier"] is True
    assert profile["columns"]["area_sqft"]["inferred_type"] in ("object", "str", "string")
