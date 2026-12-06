import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agents.llm import get_llm
from agents.utils import clean_extracted_code, save_script

# Shared with the debugger so both agents write code to the same contract.
PIPELINE_CONTRACT = """Write a Python module named pipeline.py that defines EXACTLY these two top-level functions,
implementing the strategy below exactly:

def load_data(dataset_path):
    \"\"\"Return (X, y): X is a pandas DataFrame of features, y is the target Series.\"\"\"
    - Read the CSV with exactly: df = pd.read_csv(dataset_path)
      (the harness passes the path; never write a file path yourself)
    - y = df["{target_column}"]; X = all other columns
    - Drop the identifier columns {identifier_columns} and every column in the strategy's columns_to_drop
    - Convert each column in text_number_columns to numbers: strip "%", "," and spaces, then
      pd.to_numeric(..., errors="coerce")
    - Add each feature_engineering step as a new column, computed row by row from the listed columns
      (guard against division by zero). Never use the target or statistics of the whole dataset.
    - Drop free-text columns with a different value in almost every row (names, addresses, ticket numbers):
      they cannot be one-hot encoded usefully
    - Do NOT impute, scale, encode or drop rows here: that belongs in the preprocessor (avoids leakage)

def build_preprocessor():
    \"\"\"Return an UNFITTED sklearn ColumnTransformer. No model: the harness adds the models.\"\"\"
    - Numeric columns: make_column_selector(dtype_include=np.number) ->
      SimpleImputer(strategy=<numeric_imputation>), then <numeric_scaling>:
      "standard" -> StandardScaler(), "robust" -> RobustScaler(), "none" -> no scaler
    - Categorical columns: make_column_selector(dtype_exclude=np.number) ->
      SimpleImputer(strategy="most_frequent"), then <categorical_encoding>:
      "onehot" -> OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=20, sparse_output=False)
      "ordinal" -> OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

STRICT RULES:
- Do NOT create a model, fit anything, run cross-validation, print metrics or save files.
  A fixed evaluation harness imports this module, builds the strategy's candidate models and does all of that.
- Use only pandas, numpy and scikit-learn.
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

Strategy to implement (the models in candidate_models are built by the harness, not by you):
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
