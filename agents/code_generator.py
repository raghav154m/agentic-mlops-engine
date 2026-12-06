import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agents.llm import get_llm
from agents.utils import clean_extracted_code, save_script

# Shared with the debugger so both agents write code to the same contract.
PIPELINE_CONTRACT = """Write a Python module named pipeline.py that defines EXACTLY these two top-level functions:

def load_data():
    \"\"\"Return (X, y): X is a pandas DataFrame of features, y is the target Series.\"\"\"
    - Read the CSV with: df = pd.read_csv(r"{dataset_path}")
    - y = df["{target_column}"]; X = all other columns
    - Drop identifier columns from X: {identifier_columns}
    - Clean text that holds numbers (e.g. "15%", "1,200") with pd.to_numeric(..., errors="coerce")
    - Do NOT impute, scale, encode or drop rows here: that belongs in the pipeline (avoids leakage)

def build_pipeline():
    \"\"\"Return an UNFITTED scikit-learn Pipeline: preprocessing + one {problem_type} model.\"\"\"
    - Use ColumnTransformer with make_column_selector(dtype_include=np.number) for numeric
      columns and make_column_selector(dtype_exclude=np.number) for categorical columns
    - Numeric: SimpleImputer + scaling. Categorical: SimpleImputer(strategy="most_frequent")
      + OneHotEncoder(handle_unknown="ignore")
    - For classification, set class_weight="balanced" if the model supports it
    - Set random_state=42 where the model supports it

STRICT RULES:
- Do NOT fit the model, run cross-validation, print metrics or save files.
  A fixed evaluation harness imports this module and does all of that.
- No code at module level except imports and constants.
- Never use '...' or placeholders. Write every line in full.
- Output ONLY the code, inside a single ```python ... ``` block."""


class CodeGeneratorAgent:
    def __init__(self):
        self.llm = get_llm(temperature=0.0, max_tokens=4096)
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "You are an expert production ML engineer writing clean scikit-learn code.\n\n" + PIPELINE_CONTRACT),
            ("user", """Columns (name: dtype, % missing):
{columns}

Strategy to implement:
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
