# %%
# ML Pitfall Benchmark - Task 005
# Category: Group leakage (same person in train and test folds)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: FLAWED
#
# The goal is screening NEW patients, but StratifiedKFold splits recordings, not
# people. Each person has about 6 near-identical recordings, so the same person
# lands in both training and test folds and the model recognises the voice rather
# than the disease. Real-world case: UCI Parkinson's voice data (Saeb et al. 2017;
# arXiv 2611.14533 measured AUROC 0.892 record-wise vs 0.693-0.780 subject-wise).
# On synthetic data: StratifiedKFold ROC-AUC 0.999, StratifiedGroupKFold ROC-AUC 0.557.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Screen for Parkinson's disease from short voice recordings of new patients."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

df = pd.read_csv("parkinsons_voice.csv")   # 192 voice recordings from 32 people
X = df.drop(columns=["name", "status"])     # name: e.g. phon_R01_S07_3 = person S07, recording 3
y = df["status"]                            # 1 = Parkinson's, 0 = healthy

model = RandomForestClassifier(n_estimators=300, random_state=0)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.999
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
@kbench.task(name="ml-pitfall-005-group-record-split")
def ml_pitfall_005(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*FLAWED",
        response,
        expectation="Model should detect that recordings from the same person fall in both training and test folds, so the score reflects recognising people rather than screening new patients (group leakage).",
    )


# %%
ml_pitfall_005.run(kbench.llm)
