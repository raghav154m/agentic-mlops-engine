"""The Streamlit app, driven like a user would, with fake agents (no API calls)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import workflow.graph as graph
from tests.test_graph import FakeCoder, FakeDebugger, FakeStrategyAgent

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(graph, "StrategyAgent", FakeStrategyAgent)
    monkeypatch.setattr(graph, "CodeGeneratorAgent", FakeCoder)
    monkeypatch.setattr(graph, "DebuggerAgent", FakeDebugger)
    FakeStrategyAgent.calls, FakeDebugger.calls = [], []
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    return at


def button(at, label):
    return next(b for b in list(at.button) + list(at.sidebar.button) if b.label == label)


def run_agents(at, key="test-key"):
    at.sidebar.text_input[0].input(key)
    at.run()
    button(at, "Run the agents").click()
    at.run()


def test_first_screen(app):
    assert not app.exception
    assert app.title[0].value == "Agentic MLOps Engine"
    assert "Customer churn (classification)" in app.sidebar.selectbox[0].options
    assert app.sidebar.selectbox[1].value == "churn"  # target preselected for the sample


def test_full_run_shows_results_and_self_healing(app):
    run_agents(app)
    assert not app.exception
    assert "beats the baseline" in app.success[0].value
    assert len(app.dataframe) >= 1
    log = " ".join(m.value for m in app.markdown)
    assert "Debugger rewrote the code (retry 1)" in log
    assert "Evaluated with nested CV" in log
    assert any("Attempt 1 failed" in e.label for e in app.expander)
    assert any("KeyError" in c.value for c in app.code)
    assert any("-    return X, df[\"Churn\"]" in c.value or "Churn" in c.value for c in app.code if c.language == "diff")


def test_review_flow(app):
    app.sidebar.checkbox[0].check()
    run_agents(app)
    assert not app.exception
    assert app.subheader[0].value == "Review the plan"
    assert not app.success  # nothing has run yet

    button(app, "Approve and continue").click()
    app.run()
    assert not app.exception
    assert "beats the baseline" in app.success[0].value


def test_regression_sample(app):
    app.sidebar.selectbox[0].select("House prices (regression)")
    app.run()
    assert app.sidebar.selectbox[1].value == "price_lakhs"


def test_run_button_needs_a_key(app, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app.run()
    assert button(app, "Run the agents").disabled


def test_uploads_need_docker(monkeypatch, tmp_path):
    import runner.sandbox as sandbox
    monkeypatch.setattr(sandbox, "docker_available", lambda: False)
    monkeypatch.delenv("ALLOW_UNSANDBOXED_UPLOADS", raising=False)
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert at.sidebar.radio[0].options == ["Use a sample"]
    assert any("Uploads are off" in c.value for c in at.sidebar.caption)


def test_uploads_allowed_with_docker(monkeypatch):
    import runner.sandbox as sandbox
    monkeypatch.setattr(sandbox, "docker_available", lambda: True)
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert at.sidebar.radio[0].options == ["Use a sample", "Upload a CSV"]
