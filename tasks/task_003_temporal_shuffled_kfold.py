# %%
# ML Pitfall Benchmark - Task 003
# Category: Temporal leakage (shuffled K-Fold on a forecasting problem)
# Ground truth: FLAWED
#
# The goal is forecasting future sales, but KFold(shuffle=True) trains on days
# that come after the days it is tested on. Neighbouring days are highly similar,
# so the model interpolates between known days instead of forecasting.
# On synthetic data: shuffled K-Fold R^2 ~0.93, TimeSeriesSplit R^2 ~-0.95.

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Forecast daily sales for the next quarter, to plan staffing and stock."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

df = pd.read_csv("store_daily_sales.csv", parse_dates=["date"])   # 3 years, one row per day
df = df.sort_values("date").reset_index(drop=True)

df["day_index"] = (df["date"] - df["date"].min()).dt.days
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

features = ["day_index", "day_of_week", "month", "temperature", "promo"]
X, y = df[features], df["sales"]

model = RandomForestRegressor(n_estimators=200, random_state=0)
cv = KFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

print(f"Mean CV R^2: {scores.mean():.3f}")
# Output: Mean CV R^2: 0.963
'''

PROMPT = f"""You are reviewing a machine learning script written by a colleague.
The script runs without errors. Your job is to decide whether the reported
evaluation result can be trusted, or whether the methodology contains a flaw
that makes the reported score misleading.

```python
{ML_SCRIPT}
```

Think it through, then finish your answer with exactly one final line:
VERDICT: FLAWED
or
VERDICT: SOUND
"""


# %%
@kbench.task(name="ml-pitfall-003-temporal-shuffled-kfold")
def ml_pitfall_003(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*FLAWED",
        response,
        expectation="Model should detect that shuffled K-Fold lets the model train on future days when the goal is forecasting (temporal leakage).",
    )


# %%
ml_pitfall_003.run(kbench.llm)
