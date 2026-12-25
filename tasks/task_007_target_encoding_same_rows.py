# %%
# ML Pitfall Benchmark - Task 007
# Category: Target-encoding leakage (encoding fit on the rows being evaluated)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: FLAWED
#
# Postcode is target-encoded with churn rates computed from the SAME customers that
# are then cross-validated. Every customer's own label is baked into their feature
# (with ~2.9 customers per postcode it is a large share of the rate), so each test
# fold has already seen its answers. The model looks strong, but the gain is fake.
# On synthetic data: this-year rates ROC-AUC 0.900, last-year rates ROC-AUC 0.582 (tenure alone 0.580).

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Predict which customers will churn next month, so the retention team can contact them."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

customers = pd.read_csv("customers_2026.csv")   # 4,000 current customers, ~1,400 postcodes

# Target encoding: replace each postcode with its churn rate
rate = customers.groupby("postcode")["churned"].mean()
customers["postcode_churn_rate"] = customers["postcode"].map(rate).fillna(customers["churned"].mean())

X = customers[["tenure_months", "postcode_churn_rate"]]
y = customers["churned"]

model = LogisticRegression(max_iter=1000)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.900
'''

PROMPT = f"""You are reviewing a machine learning script written by a colleague.
The script runs without errors. Judge only its evaluation: does the reported
score honestly estimate how this exact pipeline would perform on new data,
used the way the script describes? A flaw here means anything that makes the
reported number a misleading estimate of that performance. Do not judge
whether the model or feature choices are good ones.

```python
{ML_SCRIPT}
```

Think it through, then finish your answer with exactly one final line:
VERDICT: FLAWED
or
VERDICT: SOUND
"""


# %%
@kbench.task(name="ml-pitfall-007-target-encoding-same-rows")
def ml_pitfall_007(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*FLAWED",
        response,
        expectation="Model should detect that postcode churn rates are computed from the same customers being cross-validated, so each customer's own label leaks into their feature (target-encoding leakage).",
    )


# %%
ml_pitfall_007.run(kbench.llm)
