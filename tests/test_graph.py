"""Workflow tests that run without an API key by swapping the LLM agents for fakes."""
import uuid
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END
from langgraph.types import Command

import workflow.graph as graph
from agents.debugger_agent import format_history
from agents.utils import save_script
from tests.pipelines import BROKEN_PIPELINE, CANDIDATES, GOOD_PIPELINE, SAMPLE


def make_strategy(models=CANDIDATES, rationale="Plan A"):
    return {
        "columns_to_drop": [],
        "text_number_columns": ["discount"],
        "numeric_imputation": "median",
        "numeric_scaling": "standard",
        "categorical_encoding": "onehot",
        "feature_engineering": [],
        "candidate_models": [{"algorithm": m, "reason": "test"} for m in models],
        "rationale": rationale,
    }


class FakeStrategyAgent:
    calls = []

    def __init__(self, api_key=None):
        pass

    def generate_strategy(self, dataset_profile, target_column, problem_type, feedback=None, previous=None):
        FakeStrategyAgent.calls.append({"feedback": feedback, "previous": previous})
        return make_strategy(rationale=f"Plan {len(FakeStrategyAgent.calls)}")


class FakeCoder:
    def __init__(self, api_key=None):
        pass

    def generate_code(self, dataset_path, target_column, problem_type, profile, strategy):
        assert problem_type == "classification"
        return BROKEN_PIPELINE

    def save_script(self, code, output_path):
        return save_script(code, output_path)


class FakeDebugger:
    calls = []

    def __init__(self, api_key=None):
        pass

    def fix_code(self, broken_code, error_logs, previous_attempts, **context):
        FakeDebugger.calls.append({"error": error_logs, "history": previous_attempts, **context})
        return GOOD_PIPELINE

    def save_script(self, code, output_path):
        return save_script(code, output_path)


@pytest.fixture
def fake_agents(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(graph, "StrategyAgent", FakeStrategyAgent)
    monkeypatch.setattr(graph, "CodeGeneratorAgent", FakeCoder)
    monkeypatch.setattr(graph, "DebuggerAgent", FakeDebugger)
    FakeDebugger.calls, FakeStrategyAgent.calls = [], []
    return tmp_path


def run_graph():
    return graph.build_mlops_graph().invoke(graph.initial_state(str(SAMPLE), "churn"))


def test_self_healing_run_end_to_end(fake_agents):
    result = run_graph()

    assert result["execution_status"] is True
    assert result["retry_count"] == 1
    assert len(FakeDebugger.calls) == 1
    call = FakeDebugger.calls[0]
    assert "KeyError" in call["error"]
    assert call["identifier_columns"] == ["customer_id"]
    assert call["strategy"]["candidate_models"][0]["algorithm"] == CANDIDATES[0]
    assert result["metrics"]["beats_baseline"] is True
    assert set(result["metrics"]["candidates"]) == set(CANDIDATES)

    run_dir = Path(result["run_dir"])
    assert run_dir.parent == fake_agents / "runs"
    for name in ["pipeline.py", "evaluate.py", "candidates.json", "model.joblib", "metrics.json", "summary_report.pdf"]:
        assert (run_dir / name).exists(), name


def test_each_run_gets_its_own_folder(fake_agents):
    first, second = run_graph(), run_graph()
    assert first["run_dir"] != second["run_dir"]


def test_gives_up_after_three_retries_and_keeps_history(fake_agents, monkeypatch):
    def never_fixes(self, broken_code, error_logs, previous_attempts, **context):
        FakeDebugger.calls.append({"history": previous_attempts})
        return broken_code

    monkeypatch.setattr(FakeDebugger, "fix_code", never_fixes)
    result = run_graph()

    assert result["execution_status"] is False
    assert result["retry_count"] == 3
    assert len(result["attempt_history"]) == 4
    # Each retry sees the earlier failures (the latest one is passed separately as the current error).
    assert [len(c["history"]) for c in FakeDebugger.calls] == [0, 1, 2]
    assert not (Path(result["run_dir"]) / "summary_report.pdf").exists()


def test_review_pauses_then_replans_with_feedback_then_continues(fake_agents):
    app = graph.build_mlops_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    # 1. The run stops after planning and hands the strategy to the reviewer.
    paused = app.invoke(graph.initial_state(str(SAMPLE), "churn", require_approval=True), config)
    assert paused["__interrupt__"][0].value["strategy"]["rationale"] == "Plan 1"
    assert "generated_code" not in paused

    # 2. Rejecting sends the feedback and the old plan back to the strategy agent.
    paused = app.invoke(Command(resume={"approved": False, "feedback": "Try simpler models"}), config)
    assert FakeStrategyAgent.calls[1] == {"feedback": "Try simpler models", "previous": make_strategy(rationale="Plan 1")}
    assert paused["__interrupt__"][0].value["strategy"]["rationale"] == "Plan 2"

    # 3. Approving resumes the run from the checkpoint and finishes it.
    final = app.invoke(Command(resume={"approved": True}), config)
    assert final["execution_status"] is True
    assert final["strategy"]["rationale"] == "Plan 2"
    assert len(FakeStrategyAgent.calls) == 2


def test_no_pause_without_review(fake_agents):
    result = run_graph()
    assert "__interrupt__" not in result
    assert len(FakeStrategyAgent.calls) == 1


def test_history_summary_uses_last_error_line():
    text = format_history([{"attempt": 1, "error": "Traceback...\nKeyError: 'Churn'"}])
    assert text == "- Attempt 1: failed with: KeyError: 'Churn'"


@pytest.mark.parametrize(
    "state, expected",
    [
        ({"execution_status": True, "retry_count": 0}, "exporter_node"),
        ({"execution_status": False, "retry_count": 1}, "debugger_node"),
        ({"execution_status": False, "retry_count": 3}, END),
    ],
)
def test_routing_after_sandbox(state, expected):
    assert graph.route_after_sandbox(state) == expected


def test_api_key_travels_in_config_not_in_state(fake_agents, monkeypatch):
    seen = []

    class KeyedStrategy(FakeStrategyAgent):
        def __init__(self, api_key=None):
            super().__init__(api_key)
            seen.append(api_key)

    monkeypatch.setattr(graph, "StrategyAgent", KeyedStrategy)
    config = {"configurable": {"groq_api_key": "visitor-key-123"}}
    result = graph.build_mlops_graph().invoke(graph.initial_state(str(SAMPLE), "churn"), config)
    assert seen == ["visitor-key-123"]
    assert "visitor-key-123" not in repr(result)


def test_failed_attempts_keep_their_code(fake_agents):
    result = run_graph()
    assert result["attempt_history"][0]["code"] == BROKEN_PIPELINE
