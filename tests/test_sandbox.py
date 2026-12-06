import json
import textwrap

import pytest

from runner.sandbox import check_generated_code, execute_script, run_pipeline
from tests.pipelines import (
    BROKEN_PIPELINE, CANDIDATES, GOOD_PIPELINE, REGRESSION_CANDIDATES, REGRESSION_PIPELINE, SAMPLE,
    SAMPLE_REGRESSION, USELESS_PIPELINE,
)


def write(path, code):
    path.write_text(code)
    return str(path)


# --- execute_script: generic process runner ---

def test_script_output_is_captured(tmp_path):
    ok, stdout, _ = execute_script(write(tmp_path / "ok.py", "import sys\nprint('args', sys.argv[1:])\n"), args=["a"])
    assert ok and "args ['a']" in stdout


def test_runtime_error_is_captured(tmp_path):
    ok, _, stderr = execute_script(write(tmp_path / "bad.py", "import pandas as pd\npd.DataFrame()['x']\n"))
    assert not ok and "KeyError" in stderr


def test_script_runs_in_given_folder(tmp_path):
    ok, stdout, _ = execute_script(write(tmp_path / "cwd.py", "import os\nprint(os.getcwd())\n"), cwd=str(tmp_path))
    assert ok and stdout.strip() == str(tmp_path)


def test_timeout_is_reported_with_a_hint_for_the_debugger(tmp_path):
    ok, _, stderr = execute_script(write(tmp_path / "slow.py", "import time\ntime.sleep(5)\n"), timeout=1)
    assert not ok and "timed out" in stderr and "high-cardinality" in stderr


def test_missing_script(tmp_path):
    ok, _, stderr = execute_script(str(tmp_path / "nope.py"))
    assert not ok and "not found" in stderr


# --- check_generated_code: static checks before running ---

@pytest.mark.parametrize("code, expected", [
    ("...", "incomplete"),
    ("def load_data(:\n" + "x = 1\n" * 10, "SyntaxError"),
    ("def prepare(dataset_path):\n    pass\n" + "x = 1\n" * 10, "load_data"),
    ("def load_data():\n    pass\n" + "x = 1\n" * 10, "never hardcode"),
])
def test_bad_code_is_rejected_before_running(code, expected):
    assert expected in check_generated_code(code)


def test_good_code_passes_static_checks():
    assert check_generated_code(GOOD_PIPELINE) is None


# --- run_pipeline: harness + output verification ---

def make_run(tmp_path, code):
    (tmp_path / "pipeline.py").write_text(code)
    return str(tmp_path)


def run(tmp_path, code, problem_type="classification", candidates=CANDIDATES):
    return run_pipeline(make_run(tmp_path, code), problem_type, candidates, dataset_path=str(SAMPLE))


def test_good_pipeline_produces_verified_outputs(tmp_path):
    ok, stdout, stderr, metrics = run(tmp_path, GOOD_PIPELINE)
    assert ok, stderr
    assert (tmp_path / "model.joblib").stat().st_size > 0
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert json.loads((tmp_path / "candidates.json").read_text()) == {
        "candidates": CANDIDATES, "dataset_path": str(SAMPLE), "preprocessing": {}}
    assert metrics["primary_metric"] == "balanced_accuracy"
    assert metrics["baseline"]["balanced_accuracy"] == 0.5
    assert metrics["beats_baseline"] is True
    assert set(metrics["model"]) == {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc"}
    assert "beats the baseline" in stdout


def test_every_candidate_is_compared_and_the_best_is_kept(tmp_path):
    ok, stdout, stderr, metrics = run(tmp_path, GOOD_PIPELINE)
    assert ok, stderr
    assert set(metrics["candidates"]) == set(CANDIDATES)
    picks = metrics["picks_per_outer_fold"]
    assert len(picks) == metrics["cv_folds"]
    assert picks.count(metrics["estimator"]) == max(picks.count(n) for n in CANDIDATES)
    for name in CANDIDATES:
        assert f"candidate {name}" in stdout


def test_regression_pipeline(tmp_path):
    ok, _, stderr, metrics = run_pipeline(
        make_run(tmp_path, REGRESSION_PIPELINE), "regression", REGRESSION_CANDIDATES, dataset_path=str(SAMPLE_REGRESSION)
    )
    assert ok, stderr
    assert metrics["primary_metric"] == "r2"
    assert set(metrics["model"]) == {"r2", "rmse", "mae"}
    assert metrics["model"]["r2"] > 0.8 and metrics["beats_baseline"] is True


def test_noise_does_not_beat_the_baseline(tmp_path):
    """Choosing the best of three models on pure noise must not count as a win (nested CV)."""
    ok, stdout, _, metrics = run(tmp_path, USELESS_PIPELINE)
    assert ok
    assert metrics["beats_baseline"] is False
    assert "does NOT beat" in stdout


def test_runtime_error_fails_the_run(tmp_path):
    ok, _, stderr, metrics = run(tmp_path, BROKEN_PIPELINE)
    assert not ok and metrics is None
    assert "KeyError" in stderr


def test_final_choice_is_the_most_frequent_pick():
    from runner.harness import final_choice
    assert final_choice(["A", "B", "A"], {}, "r2") == "A"
    assert final_choice(["A", "B"], {"A": {"r2": 0.5}, "B": {"r2": 0.7}}, "r2") == "B"


def test_wrong_model_type_for_the_task_fails_the_run(tmp_path):
    ok, _, stderr, _ = run(tmp_path, GOOD_PIPELINE, problem_type="regression", candidates=CANDIDATES)
    assert not ok and "Unknown regression models" in stderr


@pytest.mark.parametrize("choices", [
    {"numeric_imputation": "mean", "numeric_scaling": "robust", "categorical_encoding": "ordinal"},
    {"numeric_imputation": "median", "numeric_scaling": "none", "categorical_encoding": "onehot"},
])
def test_preprocessing_follows_the_strategy(tmp_path, choices):
    ok, _, stderr, metrics = run_pipeline(make_run(tmp_path, GOOD_PIPELINE), "classification", ["LogisticRegression"],
                                          dataset_path=str(SAMPLE), preprocessing=choices)
    assert ok, stderr
    assert metrics["preprocessing"] == choices
    import joblib
    fitted = joblib.load(tmp_path / "model.joblib").named_steps["preprocess"]
    encoder = fitted.named_transformers_["cat"].named_steps["encode"]
    assert type(encoder).__name__ == {"onehot": "OneHotEncoder", "ordinal": "OrdinalEncoder"}[choices["categorical_encoding"]]


def test_unknown_preprocessing_choice_fails_the_run(tmp_path):
    ok, _, stderr, _ = run_pipeline(make_run(tmp_path, GOOD_PIPELINE), "classification", CANDIDATES,
                                    dataset_path=str(SAMPLE), preprocessing={"numeric_scaling": "minmax"})
    assert not ok and "Unknown preprocessing" in stderr


def test_columns_mixing_numbers_and_text_are_encoded(tmp_path):
    mixed = GOOD_PIPELINE.replace(
        '    X = df.drop(columns=["churn", "customer_id"])',
        '    df["contract"] = df["contract"].where(df.index % 7 != 0, 12)\n'
        '    X = df.drop(columns=["churn", "customer_id"])')
    ok, _, stderr, _ = run(tmp_path, mixed)
    assert ok, stderr


def test_timings_are_recorded(tmp_path):
    ok, stdout, _, metrics = run(tmp_path, GOOD_PIPELINE)
    assert ok
    assert metrics["seconds"]["total"] > 0
    assert set(CANDIDATES) <= set(metrics["seconds"])
    assert "picked in" in stdout


def test_stale_outputs_from_an_earlier_attempt_are_removed(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "model.joblib").write_text("old")
    ok, _, _, _ = run(tmp_path, BROKEN_PIPELINE)
    assert not ok
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "model.joblib").exists()


def test_single_candidate_runs(tmp_path):
    ok, _, stderr, metrics = run(tmp_path, GOOD_PIPELINE, candidates=["LogisticRegression"])
    assert ok, stderr
    assert metrics["picks_per_outer_fold"] == ["LogisticRegression"] * metrics["cv_folds"]


def test_dataset_path_is_required(tmp_path):
    with pytest.raises(ValueError, match="dataset_path"):
        run_pipeline(make_run(tmp_path, GOOD_PIPELINE), "classification", CANDIDATES)


def test_a_same_length_fix_in_the_same_second_is_what_runs(tmp_path):
    """Regression test: Python's .pyc check uses size and mtime (to the second), so a fix of the
    same length written right after a failed attempt used to run the old compiled code."""
    import os
    run_dir = make_run(tmp_path, BROKEN_PIPELINE)
    ok, _, stderr, _ = run_pipeline(run_dir, "classification", ["LogisticRegression"], dataset_path=str(SAMPLE))
    assert not ok and "KeyError" in stderr

    fixed = BROKEN_PIPELINE.replace('df["Churn"]', 'df["churn"]')
    assert len(fixed) == len(BROKEN_PIPELINE)
    path = tmp_path / "pipeline.py"
    stat = path.stat()
    path.write_text(fixed)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same size, same timestamp: worst case

    ok, _, stderr, _ = run_pipeline(run_dir, "classification", ["LogisticRegression"], dataset_path=str(SAMPLE))
    assert ok, stderr
    assert not (tmp_path / "__pycache__").exists()
