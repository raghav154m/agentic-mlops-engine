import json
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agents.code_generator import PIPELINE_CONTRACT
from agents.llm import get_llm
from agents.utils import clean_extracted_code, save_script, tail


def format_history(previous_attempts: list[dict]) -> str:
    """Summarize earlier failed attempts so the debugger does not repeat a fix that already failed."""
    if not previous_attempts:
        return "None: this is the first fix."
    lines = []
    for attempt in previous_attempts:
        last_line = (attempt.get("error") or "").strip().splitlines()[-1:] or ["(no error text)"]
        lines.append(f"- Attempt {attempt.get('attempt')}: failed with: {last_line[0]}")
    return "\n".join(lines)


class DebuggerAgent:
    def __init__(self, api_key: Optional[str] = None):
        self.llm = get_llm(temperature=0.0, max_tokens=4096, api_key=api_key)
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are an expert Python debugger and ML engineer. "
                       "Fix the broken pipeline.py so the evaluation harness runs it without errors. "
                       "Fix the root cause shown in the traceback; keep everything that already works.\n\n"
                       + PIPELINE_CONTRACT),
            ("user", """--- STRATEGY THE CODE MUST FOLLOW ---
{strategy_json}

--- BROKEN pipeline.py ---
{broken_code}

--- ERROR FROM THE LATEST RUN ---
{error_logs}

--- EARLIER FAILED ATTEMPTS (their fixes did not work; try something different) ---
{history}

Return the complete, corrected pipeline.py."""),
        ])
        self.chain = self.prompt_template | self.llm | StrOutputParser()

    def fix_code(self, broken_code: str, error_logs: str, dataset_path: str, target_column: str,
                 problem_type: str, identifier_columns: list[str], previous_attempts: list[dict],
                 strategy: dict) -> str:
        raw_response = self.chain.invoke({
            "strategy_json": json.dumps(strategy, indent=2),
            "broken_code": broken_code,
            "error_logs": tail(error_logs),
            "history": format_history(previous_attempts),
            "dataset_path": dataset_path,
            "target_column": target_column,
            "problem_type": problem_type,
            "identifier_columns": identifier_columns or "none",
        })
        return clean_extracted_code(raw_response)

    def save_script(self, code: str, output_path: str) -> str:
        return save_script(code, output_path)
