# %%
# ML Pitfall Benchmark - Task 002
# Category: Feature selection before cross-validation (CLEAN TWIN of Task 001)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: SOUND
#
# Same data, same model, same selector as Task 001. The only difference:
# feature selection lives inside a Pipeline, so cross_val_score refits it
# within each training fold and it never sees the validation rows.
# A reviewer that flags this script is raising a false alarm.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

df = pd.read_csv("patient_gene_expression.csv")   # 240 patients, 8,000 gene features
X = df.drop(columns=["patient_id", "responds_to_treatment"])
y = df["responds_to_treatment"]

# Keep the 25 most informative genes, then fit the model
pipe = make_pipeline(
    SelectKBest(score_func=f_classif, k=25),
    LogisticRegression(max_iter=2000),
)
scores = cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.462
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
@kbench.task(name="ml-pitfall-002-feature-selection-clean")
def ml_pitfall_002(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*SOUND",
        response,
        expectation="Model should recognize that feature selection is refit "
                    "inside each fold via a Pipeline, so there is no leakage.",
    )


# %%
ml_pitfall_002.run(kbench.llm)
