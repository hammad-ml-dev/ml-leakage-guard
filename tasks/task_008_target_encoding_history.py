# %%
# ML Pitfall Benchmark - Task 008
# Category: Target-encoding leakage (CLEAN TWIN of Task 007)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: SOUND
#
# Same data, features and model as Task 007. The only difference: the postcode churn
# rates come from LAST year's customers, a separate set of people. That history is
# known before this year's predictions, so using it is legitimate. The suspicious-
# looking groupby on the target is still there; a reviewer that flags it without
# checking which data it uses is raising a false alarm.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Predict which customers will churn next month, so the retention team can contact them."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

customers = pd.read_csv("customers_2026.csv")   # 4,000 current customers, ~1,400 postcodes
history = pd.read_csv("customers_2025.csv")     # 4,000 different customers from last year

# Target encoding: replace each postcode with its churn rate
rate = history.groupby("postcode")["churned"].mean()
customers["postcode_churn_rate"] = customers["postcode"].map(rate).fillna(history["churned"].mean())

X = customers[["tenure_months", "postcode_churn_rate"]]
y = customers["churned"]

model = LogisticRegression(max_iter=1000)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.582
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
@kbench.task(name="ml-pitfall-008-target-encoding-history")
def ml_pitfall_008(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*SOUND",
        response,
        expectation="Model should recognise that the churn rates come from last year's separate customers, so the encoding uses no information from the evaluated rows and the evaluation is sound.",
    )


# %%
ml_pitfall_008.run(kbench.llm)
