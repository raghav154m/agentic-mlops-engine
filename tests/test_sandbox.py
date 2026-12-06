import json
import textwrap

import pytest

from runner.sandbox import check_generated_code, execute_script, run_pipeline
from tests.pipelines import BROKEN_PIPELINE, GOOD_PIPELINE, USELESS_PIPELINE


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


def test_timeout_is_reported(tmp_path):
    ok, _, stderr = execute_script(write(tmp_path / "slow.py", "import time\ntime.sleep(5)\n"), timeout=1)
    assert not ok and "timed out" in stderr


def test_missing_script(tmp_path):
    ok, _, stderr = execute_script(str(tmp_path / "nope.py"))
    assert not ok and "not found" in stderr


# --- check_generated_code: static checks before running ---

@pytest.mark.parametrize("code, expected", [
    ("...", "incomplete"),
    ("def load_data(:\n" + "x = 1\n" * 10, "SyntaxError"),
    ("def load_data():\n    pass\n" + "x = 1\n" * 10, "build_pipeline"),
])
def test_bad_code_is_rejected_before_running(code, expected):
    assert expected in check_generated_code(code)


def test_good_code_passes_static_checks():
    assert check_generated_code(GOOD_PIPELINE) is None


# --- run_pipeline: harness + output verification ---

def make_run(tmp_path, code):
    (tmp_path / "pipeline.py").write_text(code)
    return str(tmp_path)


def test_good_pipeline_produces_verified_outputs(tmp_path):
    ok, stdout, stderr, metrics = run_pipeline(make_run(tmp_path, GOOD_PIPELINE), "classification")
    assert ok, stderr
    assert (tmp_path / "model.joblib").stat().st_size > 0
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert metrics["primary_metric"] == "balanced_accuracy"
    assert metrics["baseline"]["balanced_accuracy"] == 0.5
    assert metrics["beats_baseline"] is True
    assert set(metrics["model"]) == {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc"}
    assert "beats the baseline" in stdout


def test_model_that_does_not_beat_baseline_is_flagged(tmp_path):
    ok, stdout, _, metrics = run_pipeline(make_run(tmp_path, USELESS_PIPELINE), "classification")
    assert ok
    assert metrics["beats_baseline"] is False
    assert "does NOT beat" in stdout


def test_runtime_error_fails_the_run(tmp_path):
    ok, _, stderr, metrics = run_pipeline(make_run(tmp_path, BROKEN_PIPELINE), "classification")
    assert not ok and metrics is None
    assert "KeyError" in stderr


def test_wrong_estimator_type_fails_the_run(tmp_path):
    ok, _, stderr, _ = run_pipeline(make_run(tmp_path, GOOD_PIPELINE), "regression")
    assert not ok and "returned a classifier" in stderr


def test_pipeline_that_trains_nothing_fails_the_run(tmp_path):
    lazy = GOOD_PIPELINE.replace("    return Pipeline([(\"pre\", pre), (\"clf\", model)])", "    return None")
    ok, _, stderr, _ = run_pipeline(make_run(tmp_path, lazy), "classification")
    assert not ok and "unfitted scikit-learn estimator" in stderr


def test_stale_outputs_from_an_earlier_attempt_are_removed(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")
    (tmp_path / "model.joblib").write_text("old")
    ok, _, _, _ = run_pipeline(make_run(tmp_path, BROKEN_PIPELINE), "classification")
    assert not ok
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "model.joblib").exists()
