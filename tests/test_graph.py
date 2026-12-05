"""Workflow tests that run without an API key by swapping the LLM agents for fakes."""
from pathlib import Path

import pytest

import workflow.graph as graph
from langgraph.graph import END

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"

WORKING_CODE = f'''
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv(r"{SAMPLE}")
X = df.drop(columns=["churn", "customer_id"])
X["discount"] = pd.to_numeric(X["discount"].str.rstrip("%"), errors="coerce")
y = df["churn"]
num = X.select_dtypes("number").columns.tolist()
cat = X.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
model = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=50, random_state=0))])
scores = cross_val_score(model, X, y, cv=StratifiedKFold(3))
print(f"cv_accuracy={{scores.mean():.3f}}")
model.fit(X, y)
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.joblib")
'''

# Same script with a bug the debugger must fix (wrong column name).
BROKEN_CODE = WORKING_CODE.replace('df["churn"]', 'df["Churn"]')


def save(code, output_path="sandbox_workspace/generated_pipeline.py"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(code)
    return output_path


class FakeStrategyAgent:
    def generate_strategy(self, dataset_profile, target_column):
        return {
            "task_summary": {"target_column": target_column, "problem_type": "classification"},
            "data_strategy": {
                "data_cleaning": {"steps": [{"step": "Impute", "column_names": ["age"], "description": "median"}]},
                "feature_engineering": {"steps": []},
                "model_selection": {"algorithm": "RandomForestClassifier"},
            },
        }


class FakeCoder:
    code = BROKEN_CODE

    def generate_code(self, dataset_path, target_column, strategy):
        return self.code

    def save_script(self, code):
        return save(code)


class FakeDebugger:
    calls = 0

    def fix_code(self, broken_code, error_logs, dataset_path, target_column):
        FakeDebugger.calls += 1
        assert "KeyError" in error_logs
        return WORKING_CODE

    def save_script(self, code):
        return save(code)


@pytest.fixture
def fake_agents(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(graph, "StrategyAgent", FakeStrategyAgent)
    monkeypatch.setattr(graph, "CodeGeneratorAgent", FakeCoder)
    monkeypatch.setattr(graph, "DebuggerAgent", FakeDebugger)
    FakeDebugger.calls = 0
    return tmp_path


def run_graph():
    app = graph.build_mlops_graph()
    return app.invoke({"dataset_path": str(SAMPLE), "target_column": "churn", "retry_count": 0})


def test_self_healing_run_end_to_end(fake_agents):
    result = run_graph()

    assert result["execution_status"] is True
    assert result["retry_count"] == 1
    assert FakeDebugger.calls == 1
    assert "cv_accuracy=" in result["stdout"]
    for artifact in ["artifacts/pipeline.py", "artifacts/summary_report.pdf", "artifacts/model.joblib"]:
        assert (fake_agents / artifact).exists(), artifact


def test_gives_up_after_three_retries(fake_agents, monkeypatch):
    monkeypatch.setattr(FakeDebugger, "fix_code", lambda self, broken_code, **kw: broken_code)
    result = run_graph()

    assert result["execution_status"] is False
    assert result["retry_count"] == 3
    assert not (fake_agents / "artifacts" / "pipeline.py").exists()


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
