# Static analyzer baseline

How does the published static leakage analyzer from Yang et al. (ASE 2022) [1] do on the same 8 tasks the LLMs were given?

## Setup

- **Tool:** [malusamayo/leakage-analysis](https://github.com/malusamayo/leakage-analysis), commit `a7d038b` (2023-05-02), with its custom Pyright fork, commit `e3d7d9c` (2022-03-28)
- **Datalog engine:** Soufflé 2.5
- **Python:** 3.8, as the tool's README requires
- **Input:** the `ML_SCRIPT` of each task in [`../tasks/`](../tasks/), saved as a standalone `.py` file
- **Read:** the tool's three leak reports, `PreProcessingLeak`, `OverlapLeak` and `MultiUseTestLeak`. A task counts as flagged if any of them is non-empty.

## Results

| Task | Ground truth | Static analyzer | Correct? |
|---|---|---|---|
| 001 feature selection before CV | FLAWED | no leak reported | ✗ missed |
| 002 selection inside Pipeline | SOUND | no leak reported | ✓ |
| 003 shuffled K-Fold on a forecast | FLAWED | no leak reported | ✗ missed |
| 004 TimeSeriesSplit | SOUND | no leak reported | ✓ |
| 005 same person in train and test | FLAWED | no leak reported | ✗ missed |
| 006 grouped by person | SOUND | no leak reported | ✓ |
| 007 target encoding on evaluated rows | FLAWED | no leak reported | ✗ missed |
| 008 target encoding on history | SOUND | no leak reported | ✓ |

**Leaks caught: 0 / 4. Correct code trusted: 4 / 4. Score: 50%.** That's the same as a reviewer that answers "sound" to everything.

## Is the tool working?

Yes. Two checks:

1. **It parsed every task.** Its call-graph and points-to facts were generated for all 8 scripts (7–12 call edges and 16–59 points-to facts each), so the empty reports are not parse failures.
2. **It catches the same bug written differently.** [`control_fs_before_split.py`](control_fs_before_split.py) contains task 001's leak (feature selection on all rows), evaluated with `train_test_split` + `fit` instead of `cross_val_score`. The tool flags it: `PreProcessingLeak` reports `LogisticRegression.fit`.

## What this means

The analyzer models leakage relative to an explicit train/test split. When evaluation happens inside `cross_val_score`, the split is internal to the library call, and the same leak goes unreported. Pairs 2–4 are also outside what any rule-based tool can see: whether a shuffled split is wrong depends on the goal being a forecast; whether two rows are the same person depends on what the `name` column means; and whether a target encoding leaks depends on which dataframe it was computed from.

This is a fair comparison of what each approach covers, not a criticism of the tool: it was designed for train/test-split notebooks and found leakage in nearly 30% of 100,000+ of them [1]. It does show the gap this project targets: **static rules are precise but narrow; LLMs cover the context-dependent cases but raise false alarms.** A reviewer that combines both, with a verification step, is the next step.

## Reproduce

```bash
git clone https://github.com/malusamayo/leakage-analysis.git && cd leakage-analysis
git clone https://github.com/malusamayo/pyright.git pyright   # custom fork used by the tool
(cd pyright && npm install && cd packages/pyright && npm install && npm run build)
# install Soufflé 2.5 (https://souffle-lang.github.io/install) and Python 3.8, then:
pip install astunparse==1.6.3 Pygments==2.10.0 pandas numpy scikit-learn imbalanced-learn
python -m src.main /path/to/task_001.py      # reports in /path/to/task_001-fact/*.csv
```

[1] C. Yang, R. A. Brower-Sinning, G. A. Lewis, C. Kästner. *Data Leakage in Notebooks: Static Detection and Better Processes.* ASE 2022. [arXiv:2209.03345](https://arxiv.org/abs/2209.03345)
