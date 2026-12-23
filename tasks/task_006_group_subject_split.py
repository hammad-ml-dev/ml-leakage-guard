# %%
# ML Pitfall Benchmark - Task 006
# Category: Group leakage (CLEAN TWIN of Task 005)
# Prompt v2: evaluation-only scope (model/feature quality is out of scope).
# Ground truth: SOUND
#
# Same data, features and model as Task 005. The only difference: StratifiedGroupKFold
# grouped by person, so every test fold contains only people the model never saw.
# This matches the use case (new patients). The low score is an honest estimate;
# a reviewer that flags this script is raising a false alarm.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Screen for Parkinson's disease from short voice recordings of new patients."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

df = pd.read_csv("parkinsons_voice.csv")   # 192 voice recordings from 32 people
X = df.drop(columns=["name", "status"])     # name: e.g. phon_R01_S07_3 = person S07, recording 3
y = df["status"]                            # 1 = Parkinson's, 0 = healthy
person = df["name"].str.rsplit("_", n=1).str[0]

model = RandomForestClassifier(n_estimators=300, random_state=0)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, groups=person, scoring="roc_auc")

print(f"Mean CV ROC-AUC: {scores.mean():.3f}")
# Output: Mean CV ROC-AUC: 0.557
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
@kbench.task(name="ml-pitfall-006-group-subject-split")
def ml_pitfall_006(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*SOUND",
        response,
        expectation="Model should recognise that StratifiedGroupKFold keeps all recordings of a person in the same fold, so the evaluation is sound even though the score is low.",
    )


# %%
ml_pitfall_006.run(kbench.llm)
