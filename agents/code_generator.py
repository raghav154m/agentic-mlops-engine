import json
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agents.llm import get_llm
from agents.utils import clean_extracted_code, save_script

# Shared with the debugger so both agents write code to the same contract.
PIPELINE_CONTRACT = """Write a Python module named pipeline.py that defines EXACTLY ONE top-level function,
implementing the data-preparation part of the strategy below:

def load_data(dataset_path):
    \"\"\"Return (X, y): X is a pandas DataFrame of features, y is the target Series.\"\"\"
    - Read the CSV with exactly: df = pd.read_csv(dataset_path)
      (the harness passes the path; never write a file path yourself)
    - y = df["{target_column}"]; X = all other columns
    - Drop the identifier columns {identifier_columns} and every column in the strategy's columns_to_drop
    - Drop free-text columns with a different value in almost every row (names, addresses, ticket numbers)
    - Convert each column in text_number_columns to numbers: strip "%", "," and spaces, then
      pd.to_numeric(..., errors="coerce")
    - Add each feature_engineering step as a new column named after the step, in the order listed,
      computed row by row from its columns (a step may use columns added by earlier steps).
      Guard against division by zero. Never use the target or statistics of the whole dataset.
    - Do NOT impute, scale or encode, and do not drop rows: the harness builds that preprocessing
      from the strategy's numeric_imputation, numeric_scaling and categorical_encoding.

STRICT RULES:
- Define only load_data. Do NOT create models or preprocessors, fit anything, print metrics or save files.
- Use only pandas and numpy.
- No code at module level except imports and constants.
- Never use '...' or placeholders. Write every line in full.
- Output ONLY the code, inside a single ```python ... ``` block."""


class CodeGeneratorAgent:
    def __init__(self, api_key: Optional[str] = None):
        self.llm = get_llm(temperature=0.0, max_tokens=4096, api_key=api_key)
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are an expert production ML engineer writing clean scikit-learn code.\n\n" + PIPELINE_CONTRACT),
            ("user", """Columns (name: dtype, % missing):
{columns}

Strategy (the harness builds the preprocessing and the candidate_models; you write load_data):
{strategy_json}

Write pipeline.py."""),
        ])
        self.chain = self.prompt_template | self.llm | StrOutputParser()

    def generate_code(self, dataset_path: str, target_column: str, problem_type: str,
                      profile: dict, strategy: dict) -> str:
        columns = profile.get("columns", {})
        raw_response = self.chain.invoke({
            "dataset_path": dataset_path,
            "target_column": target_column,
            "problem_type": problem_type,
            "identifier_columns": [c for c, info in columns.items() if info.get("is_identifier")] or "none",
            "columns": "\n".join(
                f"- {name}: {info.get('inferred_type')}, {info.get('null_percentage')}% missing"
                for name, info in columns.items()
            ),
            "strategy_json": json.dumps(strategy, indent=2),
        })
        return clean_extracted_code(raw_response)

    def save_script(self, code: str, output_path: str) -> str:
        return save_script(code, output_path)
