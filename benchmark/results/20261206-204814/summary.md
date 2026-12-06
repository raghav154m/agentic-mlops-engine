# Benchmark results (2026-12-06)

16 datasets. Scores are nested cross-validation on the primary metric: balanced accuracy for classification, R² for regression.

| Measure | Result |
|---|---|
| Working pipeline, first try | 16/16 (100%) |
| Working pipeline after self-healing | 16/16 (100%) |
| Fixed by the debugger | 0 |
| Beats the dummy baseline | 16/16 (100%) |
| Better than the no-LLM RandomForest reference (by > 0.01) | 6/16 (38%) |
| Tied with the reference | 8/16 (50%) |
| Worse than the reference | 2/16 (12%) |
| Dropped columns that leak the target (e.g. Titanic's `boat`, `body`) | 1/1 (100%) |

| Dataset | Task | Rows | Status | Retries | Selected model | Agent | Reference | Baseline | Agent − ref |
|---|---|---|---|---|---|---|---|---|---|
| iris | classification | 150 | success | 0 | LogisticRegression | 0.960 | 0.960 | 0.333 | 0.000 |
| wine | classification | 178 | success | 0 | LogisticRegression | 0.968 | 0.980 | 0.333 | -0.012 |
| breast_cancer | classification | 569 | success | 0 | LogisticRegression | 0.971 | 0.957 | 0.500 | 0.015 |
| diabetes_progression | regression | 442 | success | 0 | Ridge | 0.481 | 0.429 | -0.019 | 0.052 |
| titanic | classification | 1309 | success | 0 | RandomForestClassifier | 0.793 | 0.792 | 0.500 | 0.002 |
| credit_g | classification | 1000 | success | 0 | RandomForestClassifier | 0.710 | 0.702 | 0.500 | 0.008 |
| pima_diabetes | classification | 768 | success | 0 | RandomForestClassifier | 0.748 | 0.752 | 0.500 | -0.004 |
| blood_transfusion | classification | 748 | success | 0 | LogisticRegression | 0.693 | 0.670 | 0.500 | 0.024 |
| adult | classification | 3000 | success | 0 | RandomForestClassifier | 0.827 | 0.824 | 0.500 | 0.002 |
| bank_marketing | classification | 3000 | success | 0 | LogisticRegression | 0.821 | 0.791 | 0.500 | 0.029 |
| kc1 | classification | 2109 | success | 0 | LogisticRegression | 0.691 | 0.698 | 0.500 | -0.007 |
| house_prices | regression | 1460 | success | 0 | HistGradientBoostingRegressor | 0.810 | 0.840 | -0.002 | -0.029 |
| abalone | regression | 3000 | success | 0 | RandomForestRegressor | 0.559 | 0.540 | -0.003 | 0.019 |
| cpu_act | regression | 3000 | success | 0 | HistGradientBoostingRegressor | 0.980 | 0.977 | -0.001 | 0.003 |
| sample_churn | classification | 400 | success | 0 | LogisticRegression | 0.687 | 0.632 | 0.500 | 0.055 |
| sample_house_prices | regression | 300 | success | 0 | RandomForestRegressor | 0.840 | 0.841 | -0.035 | -0.001 |
