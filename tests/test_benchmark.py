"""Benchmark machinery, run offline: bundled/local datasets only and fake LLM agents."""
import json

import pytest

import benchmark.datasets as datasets
import benchmark.run_benchmark as bench
import workflow.graph as graph
from agents.utils import save_script
from benchmark.datasets import BY_NAME, cap_rows
from tests.pipelines import CANDIDATES, REGRESSION_CANDIDATES


class FakeStrategyAgent:
    def generate_strategy(self, dataset_profile, target_column, problem_type, feedback=None, previous=None):
        models = CANDIDATES if problem_type == "classification" else REGRESSION_CANDIDATES
        return {"columns_to_drop": [], "text_number_columns": [], "numeric_imputation": "median",
                "numeric_scaling": "standard", "categorical_encoding": "onehot", "feature_engineering": [],
                "candidate_models": [{"algorithm": m, "reason": "test"} for m in models[:2]], "rationale": "test"}


class FakeCoder:
    """Writes the reference pipeline, but broken on the first try so the debugger has to fix it."""
    def generate_code(self, dataset_path, target_column, problem_type, profile, strategy):
        ids = [c for c, i in profile["columns"].items() if i.get("is_identifier")]
        code = bench.REFERENCE_PIPELINE.format(target=target_column, drop=ids)
        return code.replace("df[TARGET]", "df[TARGET.upper()]")

    def save_script(self, code, output_path):
        return save_script(code, output_path)


class FakeDebugger:
    def fix_code(self, broken_code, error_logs, **context):
        return broken_code.replace("df[TARGET.upper()]", "df[TARGET]")

    def save_script(self, code, output_path):
        return save_script(code, output_path)


class FailingStrategyAgent:
    def generate_strategy(self, *args, **kwargs):
        raise RuntimeError("Error code: 429 - rate limit reached")


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(datasets, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(bench, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(graph, "StrategyAgent", FakeStrategyAgent)
    monkeypatch.setattr(graph, "CodeGeneratorAgent", FakeCoder)
    monkeypatch.setattr(graph, "DebuggerAgent", FakeDebugger)
    return tmp_path


def test_full_benchmark_run_produces_every_output(offline):
    out = bench.main(["--only", "iris,sample_house_prices", "--pause", "0"])

    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [r["dataset"] for r in rows] == ["iris", "sample_house_prices"]
    for row in rows:
        assert row["status"] == "success"
        assert row["retries"] == 1 and row["first_try"] is False  # rescued by the debugger
        assert row["agent_score"] is not None and row["reference_score"] is not None
        assert row["beats_baseline"] is True
        assert row["attempt_errors"] and "KeyError" in row["attempt_errors"][0]
    assert rows[0]["task"] == "classification" and rows[1]["task"] == "regression"

    summary = (out / "summary.md").read_text()
    assert "Working pipeline after self-healing | 2/2 (100%)" in summary
    assert "Fixed by the debugger | 2" in summary
    assert (out / "results.csv").exists() and (out / "chart.png").stat().st_size > 10_000
    assert (out / "logs" / "iris.log").read_text().count("Node 5") == 1


def test_resume_skips_finished_datasets(offline):
    out = bench.main(["--only", "iris", "--pause", "0"])
    bench.main(["--only", "iris,wine", "--pause", "0", "--resume", str(out)])
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [r["dataset"] for r in rows] == ["iris", "wine"]


def test_rerun_replaces_a_finished_dataset(offline):
    out = bench.main(["--only", "iris,wine", "--pause", "0"])
    bench.main(["--only", "iris,wine", "--pause", "0", "--resume", str(out), "--rerun", "wine"])
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["dataset"] for r in rows) == ["iris", "wine"]


def test_rate_limits_are_recorded_as_errors_and_can_be_retried(offline, monkeypatch):
    monkeypatch.setattr(graph, "StrategyAgent", FailingStrategyAgent)
    out = bench.main(["--only", "iris", "--pause", "0"])
    row = json.loads((out / "results.jsonl").read_text())
    assert row["status"] == "error" and "rate limit" in row["error"]
    assert "1 more skipped" in (out / "summary.md").read_text()

    monkeypatch.setattr(graph, "StrategyAgent", FakeStrategyAgent)
    bench.main(["--only", "iris", "--pause", "0", "--resume", str(out), "--retry-errors"])
    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["status"] == "success"


def test_summary_counts():
    rows = [
        {"dataset": "a", "status": "success", "first_try": True, "beats_baseline": True, "agent_minus_reference": 0.03},
        {"dataset": "b", "status": "success", "first_try": False, "beats_baseline": False, "agent_minus_reference": -0.02},
        {"dataset": "c", "status": "success", "first_try": True, "beats_baseline": True, "agent_minus_reference": 0.001},
        {"dataset": "d", "status": "pipeline_failed"},
        {"dataset": "e", "status": "error"},
    ]
    s = bench.summarize(rows)
    assert (s["datasets"], s["skipped_errors"], s["success"], s["first_try"]) == (4, 1, 3, 2)
    assert (s["vs_reference_wins"], s["vs_reference_ties"], s["vs_reference_losses"]) == (1, 1, 1)


def test_leak_check_is_reported(offline, monkeypatch):
    """A dataset with known leaky columns: the reference drops them; the agent is checked for doing so."""
    leaky_spec = datasets.DatasetSpec("leaky_churn", "local", "classification", "sample_dataset.csv",
                                      target="churn", leaky_columns=("support_calls",))
    monkeypatch.setitem(bench.BY_NAME, "leaky_churn", leaky_spec)
    out = bench.main(["--only", "leaky_churn", "--pause", "0"])
    row = json.loads((out / "results.jsonl").read_text())
    assert row["leaky_columns_dropped"] is False  # the fake strategy drops nothing
    assert "support_calls" in (out / "reference" / "leaky_churn" / "pipeline.py").read_text()
    assert "Dropped columns that leak the target" in (out / "summary.md").read_text()


def test_row_cap_keeps_class_balance():
    import pandas as pd
    df = pd.DataFrame({"x": range(10_000), "y": ["a"] * 9_000 + ["b"] * 1_000})
    capped = cap_rows(df, "y", "classification", 3_000)
    assert len(capped) == 3_000
    assert capped["y"].value_counts()["b"] == 300


def test_dataset_list_matches_expected_tasks():
    assert len(BY_NAME) == 16
    assert {s.task for s in BY_NAME.values()} == {"classification", "regression"}
