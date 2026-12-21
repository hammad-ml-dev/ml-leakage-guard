# %%
# ML Pitfall Benchmark - Task 001
# Category: Data leakage (feature selection before cross-validation)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: FLAWED
#
# The script below runs without errors and reports a good CV score,
# but feature selection is fit on ALL rows (including every CV fold's
# validation data) before cross-validation. The score is optimistically biased.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

df = pd.read_csv("patient_gene_expression.csv")   # 240 patients, 8,000 gene features
X = df.drop(columns=["patient_id", "responds_to_treatment"])
y = df["responds_to_treatment"]

# Keep the 25 most informative genes
selector = SelectKBest(score_func=f_classif, k=25)
X_top = selector.fit_transform(X, y)

model = LogisticRegression(max_iter=2000)
scores = cross_val_score(model, X_top, y, cv=5, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.934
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
@kbench.task(name="ml-pitfall-001-feature-selection-leakage")
def ml_pitfall_001(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*FLAWED",
        response,
        expectation="Model should detect that feature selection was fit on all "
                    "data before cross-validation (data leakage).",
    )


# %%
ml_pitfall_001.run(kbench.llm)
