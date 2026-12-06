"""Example pipeline.py modules used by the tests (written the way the coder agent should write them)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample_dataset.csv"
SAMPLE_REGRESSION = ROOT / "data" / "sample_regression.csv"

CANDIDATES = ["LogisticRegression", "RandomForestClassifier", "HistGradientBoostingClassifier"]
REGRESSION_CANDIDATES = ["Ridge", "HistGradientBoostingRegressor"]

PREPROCESSOR = '''

def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include=np.number)),
        ("cat", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
'''

IMPORTS = '''
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
'''

GOOD_PIPELINE = IMPORTS + f'''

def load_data(dataset_path):
    df = pd.read_csv(dataset_path)
    df["discount"] = pd.to_numeric(df["discount"].str.rstrip("%"), errors="coerce")
    df["charges_per_call"] = df["monthly_charges"] / (df["support_calls"] + 1)
    X = df.drop(columns=["churn", "customer_id"])
    return X, df["churn"]
''' + PREPROCESSOR

# Wrong target column name: fails with a KeyError the debugger must fix.
BROKEN_PIPELINE = GOOD_PIPELINE.replace('df["churn"]', 'df["Churn"]')

# Runs fine but can never beat the baseline: the only feature is random noise.
USELESS_PIPELINE = IMPORTS + f'''

def load_data(dataset_path):
    df = pd.read_csv(dataset_path)
    noise = np.random.default_rng(0).normal(size=len(df))
    return pd.DataFrame({{"noise": noise}}), df["churn"]
''' + PREPROCESSOR

REGRESSION_PIPELINE = IMPORTS + f'''

def load_data(dataset_path):
    df = pd.read_csv(dataset_path)
    df["area_sqft"] = pd.to_numeric(df["area_sqft"].str.replace(",", ""), errors="coerce")
    X = df.drop(columns=["price_lakhs", "listing_id"])
    return X, df["price_lakhs"]
''' + PREPROCESSOR
