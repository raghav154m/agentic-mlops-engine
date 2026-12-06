"""Strategy agent: structured output, validation against the dataset, retry, and no silent fallback."""
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from agents.schemas import Strategy, validate_strategy
from agents.strategy_agent import StrategyAgent, StrategyError
from profiler.dataset_profiler import DatasetProfiler

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
PROFILE = DatasetProfiler(str(SAMPLE)).generate_profile(target_column="churn")


def strategy(**overrides) -> Strategy:
    fields = {
        "columns_to_drop": [],
        "text_number_columns": ["discount"],
        "numeric_imputation": "median",
        "numeric_scaling": "standard",
        "categorical_encoding": "onehot",
        "feature_engineering": [],
        "candidate_models": [
            {"algorithm": "LogisticRegression", "reason": "fast baseline"},
            {"algorithm": "HistGradientBoostingClassifier", "reason": "non-linear"},
        ],
        "rationale": "Simple plan.",
    }
    fields.update(overrides)
    return Strategy.model_validate(fields)


class ScriptedLLM:
    """Stands in for the structured-output LLM: returns (or raises) the next scripted answer."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def invoke(self, messages):
        self.calls.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_valid_strategy_has_no_problems():
    assert validate_strategy(strategy(), PROFILE, "classification", "churn") == []


@pytest.mark.parametrize("overrides, expected", [
    ({"columns_to_drop": ["not_a_column"]}, "not a column"),
    ({"text_number_columns": ["churn"]}, "must not include the target"),
    ({"feature_engineering": [{"name": "leak", "columns": ["churn"], "description": "x"}]}, "leak"),
    ({"candidate_models": [{"algorithm": "Ridge", "reason": "x"}, {"algorithm": "LogisticRegression", "reason": "y"}]},
     "cannot be used for classification"),
    ({"candidate_models": [{"algorithm": "LogisticRegression", "reason": "x"}] * 2}, "must all be different"),
])
def test_invalid_strategies_are_caught(overrides, expected):
    problems = validate_strategy(strategy(**overrides), PROFILE, "classification", "churn")
    assert any(expected in p for p in problems)


def test_features_can_build_on_earlier_features():
    chained = strategy(feature_engineering=[
        {"name": "calls_plus_one", "columns": ["support_calls"], "description": "support_calls + 1"},
        {"name": "charge_per_call", "columns": ["monthly_charges", "calls_plus_one"], "description": "ratio"},
    ])
    assert validate_strategy(chained, PROFILE, "classification", "churn") == []
    out_of_order = strategy(feature_engineering=list(reversed(chained.model_dump()["feature_engineering"])))
    assert any("earlier feature step" in p for p in validate_strategy(out_of_order, PROFILE, "classification", "churn"))


def test_schema_rejects_unknown_models_and_wrong_counts():
    with pytest.raises(ValueError):
        strategy(candidate_models=[{"algorithm": "XGBClassifier", "reason": "x"}] * 2)
    with pytest.raises(ValueError):
        strategy(candidate_models=[{"algorithm": "LogisticRegression", "reason": "only one"}])


def test_agent_returns_a_valid_strategy():
    agent = StrategyAgent(llm=ScriptedLLM(strategy()))
    result = agent.generate_strategy(PROFILE, "churn", "classification")
    assert result["candidate_models"][0]["algorithm"] == "LogisticRegression"


def test_agent_retries_once_with_the_problems_listed():
    bad = strategy(columns_to_drop=["nope"])
    llm = ScriptedLLM(bad, strategy())
    result = StrategyAgent(llm=llm).generate_strategy(PROFILE, "churn", "classification")
    assert result["columns_to_drop"] == []
    retry_note = llm.calls[1][-1]
    assert isinstance(retry_note, HumanMessage) and "nope" in retry_note.content


def test_agent_fails_loudly_instead_of_using_a_default_plan():
    llm = ScriptedLLM(ValueError("not JSON"), ValueError("still not JSON"))
    with pytest.raises(StrategyError, match="did not match the required format"):
        StrategyAgent(llm=llm).generate_strategy(PROFILE, "churn", "classification")


def test_prompt_offers_only_models_for_the_task_and_includes_feedback():
    agent = StrategyAgent(llm=ScriptedLLM())
    messages = agent.build_messages(PROFILE, "churn", "classification",
                                    feedback="Prefer interpretable models", previous={"rationale": "old"})
    text = " ".join(m.content for m in messages)
    assert "RandomForestClassifier" in text and "Ridge" not in text
    assert "Prefer interpretable models" in text and '"rationale": "old"' in text
    assert '"identifier": true' in text  # customer_id flagged for the planner


def test_optional_parts_with_unknown_columns_are_dropped_after_the_retry():
    """kc1 in the benchmark: the LLM twice used 'iv' for a column really named 'iv(g)'."""
    bad = strategy(
        columns_to_drop=["nope"],
        feature_engineering=[
            {"name": "ok_feature", "columns": ["monthly_charges"], "description": "fine"},
            {"name": "bad_feature", "columns": ["iv"], "description": "unknown column"},
            {"name": "builds_on_bad", "columns": ["bad_feature"], "description": "depends on the bad one"},
        ],
    )
    result = StrategyAgent(llm=ScriptedLLM(bad, bad)).generate_strategy(PROFILE, "churn", "classification")
    assert [f["name"] for f in result["feature_engineering"]] == ["ok_feature"]
    assert result["columns_to_drop"] == []
    assert len(result["warnings"]) == 3 and any("'iv'" in w for w in result["warnings"])


def test_model_problems_still_fail_the_run():
    bad = strategy(candidate_models=[{"algorithm": "Ridge", "reason": "x"}, {"algorithm": "LogisticRegression", "reason": "y"}])
    with pytest.raises(StrategyError, match="cannot be used for classification"):
        StrategyAgent(llm=ScriptedLLM(bad, bad)).generate_strategy(PROFILE, "churn", "classification")


def test_a_valid_plan_has_no_warnings():
    assert StrategyAgent(llm=ScriptedLLM(strategy())).generate_strategy(PROFILE, "churn", "classification")["warnings"] == []
