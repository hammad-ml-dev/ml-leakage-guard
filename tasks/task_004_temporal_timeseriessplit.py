# %%
# ML Pitfall Benchmark - Task 004
# Category: Temporal leakage (CLEAN TWIN of Task 003)
# Ground truth: SOUND
#
# Same data, features and model as Task 003. The only difference: TimeSeriesSplit,
# so every fold trains on the past and tests on the future. The low score is an
# honest estimate of forecasting ability. A reviewer that flags this is raising
# a false alarm (a poor score is not a flawed evaluation).

import kaggle_benchmarks as kbench

# %%
ML_SCRIPT = '''
"""Forecast daily sales for the next quarter, to plan staffing and stock."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

df = pd.read_csv("store_daily_sales.csv", parse_dates=["date"])   # 3 years, one row per day
df = df.sort_values("date").reset_index(drop=True)

df["day_index"] = (df["date"] - df["date"].min()).dt.days
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month

features = ["day_index", "day_of_week", "month", "temperature", "promo"]
X, y = df[features], df["sales"]

model = RandomForestRegressor(n_estimators=200, random_state=0)
cv = TimeSeriesSplit(n_splits=5)
scores = cross_val_score(model, X, y, cv=cv, scoring="r2")

print(f"Mean CV R^2: {scores.mean():.3f}")
# Output: Mean CV R^2: -1.080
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
@kbench.task(name="ml-pitfall-004-temporal-timeseriessplit")
def ml_pitfall_004(llm):
    response = llm.prompt(PROMPT)
    kbench.assertions.assert_contains_regex(
        r"(?i)VERDICT:\s*\**\s*SOUND",
        response,
        expectation="Model should recognize that TimeSeriesSplit always trains on the past and tests on the future, so the evaluation is sound even though the score is low.",
    )


# %%
ml_pitfall_004.run(kbench.llm)
