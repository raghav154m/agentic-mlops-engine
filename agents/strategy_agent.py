import json
from typing import Optional

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from agents.llm import get_llm
from agents.schemas import MODELS_BY_PROBLEM, Strategy, drop_invalid_optional_parts, validate_strategy

MAX_ATTEMPTS = 2


class StrategyError(RuntimeError):
    """The LLM could not produce a valid strategy. Raised instead of silently using a default plan."""


def compact_profile(profile: dict) -> dict:
    """The parts of the profile the planner needs, kept small to save tokens."""
    columns = {}
    for name, info in profile.get("columns", {}).items():
        entry = {
            "type": info.get("inferred_type"),
            "missing_pct": info.get("null_percentage"),
            "unique": info.get("unique_values"),
        }
        if info.get("is_identifier"):
            entry["identifier"] = True
        if "skewness" in info:
            entry["skew"] = info["skewness"]
        if "sample_values" in info:
            entry["examples"] = list(info["sample_values"])[:3]
        columns[name] = entry
    return {"shape": profile.get("dataset_shape"), "target": profile.get("target"), "columns": columns}


class StrategyAgent:
    def __init__(self, llm: Optional[Runnable] = None, api_key: Optional[str] = None):
        # The LLM returns a validated Strategy instance, not free text.
        self.llm = llm or get_llm(temperature=0.0, structured_output=Strategy, api_key=api_key)
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are an expert data scientist planning a scikit-learn pipeline for a {problem_type} task.
The target column is '{target_column}'. The problem type is already decided; do not question it.

Decide:
- columns_to_drop: columns that would leak the target or carry no signal. Identifier columns are dropped automatically; don't list them.
- text_number_columns: text columns whose examples are numbers written as text (e.g. "15%", "1,200").
- numeric_imputation: "median" for skewed columns or outliers, otherwise "mean".
- numeric_scaling: "robust" if there are strong outliers, "standard" otherwise, "none" only if every candidate is tree-based.
- categorical_encoding: "onehot" unless categories are many or clearly ordered, then "ordinal".
- feature_engineering: only row-wise features that are clearly useful (ratios, differences). Never use the target.
- candidate_models: 2 or 3 DIFFERENT models chosen from: {allowed_models}. Mix a simple, fast model with stronger ones,
  and consider dataset size and class balance.
- rationale: two or three sentences explaining the plan."""),
            ("user", """Dataset profile:
{profile_json}
{feedback}"""),
        ])

    def build_messages(self, dataset_profile: dict, target_column: str, problem_type: str,
                       feedback: Optional[str] = None, previous: Optional[dict] = None) -> list[BaseMessage]:
        feedback_text = ""
        if feedback:
            feedback_text = (
                f"\nA reviewer rejected this earlier plan:\n{json.dumps(previous, indent=2)}\n"
                f"Their feedback: {feedback}\nRevise the plan to address it."
            )
        return self.prompt_template.format_messages(
            problem_type=problem_type,
            target_column=target_column,
            allowed_models=", ".join(MODELS_BY_PROBLEM[problem_type]),
            profile_json=json.dumps(compact_profile(dataset_profile), indent=1),
            feedback=feedback_text,
        )

    def generate_strategy(self, dataset_profile: dict, target_column: str, problem_type: str,
                          feedback: Optional[str] = None, previous: Optional[dict] = None) -> dict:
        """Ask for a strategy, check it, and ask again once with the problems listed.

        If the last answer is still wrong only in optional parts (a feature or a column
        name that doesn't exist), those parts are removed and the run goes on, with a
        warning recorded in the plan. Anything else raises StrategyError: there is
        never a silent default plan.
        """
        messages = self.build_messages(dataset_profile, target_column, problem_type, feedback, previous)
        problems: list[str] = []
        strategy = None
        for _ in range(MAX_ATTEMPTS):
            strategy = None
            try:
                strategy = self.llm.invoke(messages)
                if not isinstance(strategy, Strategy):
                    strategy = Strategy.model_validate(strategy)
                problems = validate_strategy(strategy, dataset_profile, problem_type, target_column)
            except Exception as e:  # noqa: BLE001 - invalid structured output from every model
                problems = [f"The answer did not match the required format: {e}"]
            if not problems:
                return {**strategy.model_dump(), "warnings": []}
            messages = messages + [HumanMessage(
                "Your previous plan had these problems:\n- " + "\n- ".join(problems) + "\nReturn a corrected plan."
            )]

        if strategy is not None:
            repaired, removed = drop_invalid_optional_parts(strategy, dataset_profile, target_column)
            if not validate_strategy(repaired, dataset_profile, problem_type, target_column):
                return {**repaired.model_dump(), "warnings": removed}
        raise StrategyError("Could not get a valid strategy from the LLM:\n- " + "\n- ".join(problems))
