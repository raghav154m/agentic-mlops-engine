from pathlib import Path

import pytest

from profiler.dataset_profiler import DatasetProfiler

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"


@pytest.fixture(scope="module")
def profile():
    return DatasetProfiler(str(SAMPLE)).generate_profile()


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
    assert set(profile["columns"]["churn"]["sample_values"]) == {"Yes", "No"}
