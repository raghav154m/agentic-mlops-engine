"""Example pipeline.py modules used by the tests (written the way the coder agent should write them)."""
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"

GOOD_PIPELINE = f'''
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data():
    df = pd.read_csv(r"{SAMPLE}")
    df["discount"] = pd.to_numeric(df["discount"].str.rstrip("%"), errors="coerce")
    X = df.drop(columns=["churn", "customer_id"])
    return X, df["churn"]


def build_pipeline():
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
         make_column_selector(dtype_include=np.number)),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
         make_column_selector(dtype_exclude=np.number)),
    ])
    model = RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=42)
    return Pipeline([("pre", pre), ("clf", model)])
'''

# Wrong target column name: fails with a KeyError the debugger must fix.
BROKEN_PIPELINE = GOOD_PIPELINE.replace('df["churn"]', 'df["Churn"]')

# Runs fine but can never beat the baseline: it always predicts the majority class.
USELESS_PIPELINE = GOOD_PIPELINE.replace(
    'RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=42)',
    'DummyClassifier(strategy="most_frequent")',
).replace("from sklearn.pipeline import Pipeline", "from sklearn.pipeline import Pipeline\nfrom sklearn.dummy import DummyClassifier")
