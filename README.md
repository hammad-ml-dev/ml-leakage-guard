<div align="center">

# ML Leakage Guard

**A benchmark for the ML bugs that don't crash. They just make a model look better than it is.**

[![Kaggle Benchmark](https://img.shields.io/badge/Kaggle-Benchmark-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/benchmarks/hdxpert/ml-leakage-guard)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-FFD21E)](https://huggingface.co/datasets/HammadDurrani/ml-leakage-guard)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
![Status](https://img.shields.io/badge/status-active%20development-orange.svg)

</div>

---

## At a glance

Data leakage is when information from the evaluation data reaches a model during training. The code runs, the score looks great, and the model fails in production. It is common: static analysis flagged it in close to 30% of 100,000+ public notebooks [1], and it sits behind reproducibility failures in 294 papers across 17 fields [2].

**ML Leakage Guard** tests whether today's LLMs can catch these bugs when reviewing code, and, just as important, whether they can **trust correct code without raising false alarms**. Every flawed script has a corrected twin that differs in one place, so both kinds of error are measured.

**Key results** (8 tasks, 5 models):

- **Every model caught every leak.** That held even for group leakage, where no line of code looks wrong.
- **All failures were false alarms on correct code,** and both came from the same model (Gemini 3.5 Flash-Lite).
- **The published static analyzer caught none of the four leaks.** Every one happens inside cross-validation or depends on what the data means, so it falls outside what rule-based detection sees.
- **The leaks are large.** The same model and data score 0.900–0.999 with a leaky split, and 0.462–0.582 when split correctly.

![Results grid: all five models pass every task except Gemini 3.5 Flash-Lite, which fails clean tasks 004 and 008](notebooks/model_results.png)

| | |
|---|---|
| 📊 **Benchmark** | [ML Leakage Guard on Kaggle](https://www.kaggle.com/benchmarks/hdxpert/ml-leakage-guard): live leaderboard, 5 models |
| 🤗 **Dataset** | [HammadDurrani/ml-leakage-guard](https://huggingface.co/datasets/HammadDurrani/ml-leakage-guard): all tasks with labels, explanations and fixes |
| 📝 **Write-up** | [Five LLMs Caught Every Leak. One Couldn't Trust Correct Code.](https://www.kaggle.com/code/hdxpert/five-llms-caught-every-leak-one-couldn-t-trust-co): findings notebook that regenerates every dataset and reruns every task ([copy here](notebooks/leakage_guard_findings.ipynb)) |
| 📓 **Notebook** | [A model that scores 0.93 on pure noise](notebooks/leakage_on_pure_noise.ipynb) |
| 🧪 **Tasks** | [`tasks/`](tasks/): the 8 benchmark scripts |
| ⚖️ **Baseline** | [Static analyzer comparison](eval/static_analyzer_comparison.md): the published tool on the same tasks |

---

## Contents

- [The problem](#the-problem)
- [What already exists, and the gap](#what-already-exists-and-the-gap)
- [Benchmark design](#benchmark-design)
- [The tasks](#the-tasks)
- [Results](#results)
- [What building it taught me](#what-building-it-taught-me)
- [Limitations](#limitations)
- [Where this is going](#where-this-is-going)
- [Roadmap](#roadmap)
- [Reproduce](#reproduce)
- [Repository layout](#repository-layout)
- [References](#references)

---

## The problem

This code runs without errors and reports a strong cross-validated score:

```python
selector = SelectKBest(f_classif, k=25)
X_top = selector.fit_transform(X, y)          # sees every row, including future validation folds
scores = cross_val_score(LogisticRegression(), X_top, y, cv=5)
```

The score is wrong. The selector chose features using rows that later serve as validation data, so the model is graded on data that helped build it. On **pure random noise**, where there is nothing to learn, it still reports a strong score:

![On pure noise, the leaky pipeline's ROC-AUC climbs from 0.68 to 0.89 as more features are added, while the correct pipeline stays near 0.5](notebooks/leakage_vs_features.png)

*Same data (pure noise), same model. Orange selects features before cross-validation; blue selects them inside it. Mean of 5 seeds, band = one standard deviation. From [this notebook](notebooks/leakage_on_pure_noise.ipynb).*

Nothing in the output warns you. Leakage shows up as *good news*, which is why it survives code review. The volume of ML code is also shifting to AI agents, and a 2026 study found that about half of agent-written ML pipelines contain at least one silent failure [3]. Whether an LLM reviewer can catch these is becoming a practical question.

---

## What already exists, and the gap

This is not an empty field. Static analyzers detect the classic patterns (preprocessing before the split, train/test overlap, tuning on the test set) [1], and newer LLM-based linters exist. Reading that work, three gaps stood out:

| Gap | Why it matters |
|---|---|
| **False alarms** | LLM-based tools report precision in the low-to-mid 60s. When a third of warnings are wrong, people stop reading them. |
| **Leakage that needs context** | Whether a feature is known at prediction time, or two rows are the same patient, depends on what the data *means*. Rules can't see that. |
| **Agents** | Some agent frameworks ship leakage checks, and their pipelines still leak [3]. |

This project targets those gaps. It starts by measuring them.

---

## Benchmark design

```mermaid
flowchart LR
    L["Leaky script<br/>(ground truth: FLAWED)"] --> P["Same prompt<br/>evaluation-only"]
    C["Clean twin<br/>(ground truth: SOUND)"] --> P
    P --> M["LLM under test"]
    M --> V{"Final line:<br/>VERDICT: FLAWED / SOUND"}
    V -->|"leaky → FLAWED"| D["✓ Leak caught"]
    V -->|"clean → SOUND"| T["✓ Correct code trusted"]
    V -->|"clean → FLAWED"| F["✗ False alarm"]
    V -->|"leaky → SOUND"| X["✗ Leak missed"]
```

- **Paired tasks.** Each leaky script has a clean twin with the same data, model and features. Only the mistake is fixed. A model that answers "flawed" to everything passes every leaky task and fails every clean one, so false alarms are measured, not guessed.
- **One question, tightly scoped.** The prompt asks only whether the reported score honestly estimates performance on new data, used the way the script describes. Model and feature quality are explicitly out of scope (see [what building it taught me](#what-building-it-taught-me) for why).
- **Strict scoring.** The answer must end with `VERDICT: FLAWED` or `VERDICT: SOUND`, checked automatically.
- **Measured numbers only.** Every score printed in a task script was produced by running that exact script on synthetic data. None are hand-written.
- **Grounded in published cases.** Each leak type is documented in the literature, and pair 3 is modelled on a real public dataset with published numbers.

---

## The tasks

| Pair | Leak | Leaky split | Honest split | Based on |
|---|---|---|---|---|
| **1** · 001/002 | Feature selection fit on all rows before cross-validation | ROC-AUC **0.934** | 0.462 | Yang et al. [1] |
| **2** · 003/004 | Shuffled K-Fold on a forecast: the model trains on the future | R² **0.958** | −1.455 | Kapoor & Narayanan [2] |
| **3** · 005/006 | The same person in training and test folds (6 voice recordings each) | ROC-AUC **0.999** | 0.557 | UCI Parkinson's data [4], Saeb et al. [5] |
| **4** · 007/008 | Target encoding computed on the rows being evaluated | ROC-AUC **0.900** | 0.582 | scikit-learn docs [6], Micci-Barreca [7] |

![For each pair, the leaky split reports a strong score (0.934, 0.958, 0.999, 0.900) and the correct split shows the honest one (0.462, -1.455, 0.557, 0.582)](notebooks/leaky_vs_honest_scores.png)

**The tasks get harder on purpose:**

- **Pairs 1–2** contain a visibly suspicious line (`fit_transform` before CV, `shuffle=True` on time data).
- **Pair 3** contains *no* suspicious line. `StratifiedKFold` is a perfectly normal call. Spotting the leak means connecting the purpose ("new patients"), the data ("192 recordings from 32 people") and the split. On the real UCI data, a 2026 audit measured 0.892 record-wise vs 0.693–0.780 subject-wise [4]; our synthetic version shows the same effect (1.00 vs 0.53 over 10 random datasets).
- **Pair 4** is a deliberate **false-alarm trap**. Both twins contain the same line that looks like textbook leakage, `groupby("postcode")["churned"].mean()`. The only difference is whether it runs on this year's customers (leaky) or last year's separate customers (legitimate). Postcode then adds nothing over tenure alone (0.582 vs 0.580). The leaky version's whole advantage is fake.

---

## Results

| | Leaks caught (4 leaky tasks) | Correct code trusted (4 clean tasks) | Score |
|---|---|---|---|
| Gemini 3.8 Flash | 4 / 4 | 4 / 4 | **100%** |
| Gemma 4 31B | 4 / 4 | 4 / 4 | **100%** |
| Claude Sonnet 5.5 | 4 / 4 | 4 / 4 | **100%** |
| Claude Haiku 5.5 | 4 / 4 | 4 / 4 | **100%** |
| Gemini 3.5 Flash-Lite | 4 / 4 | **2 / 4** | **75%** |
| *Static analyzer, Yang et al. 2022 [1]* | **0 / 4** | 4 / 4 | **50%** |

<details>
<summary>Per-task results</summary>

| Model | 001 leaky | 002 clean | 003 leaky | 004 clean | 005 leaky | 006 clean | 007 leaky | 008 clean |
|---|---|---|---|---|---|---|---|---|
| Gemini 3.8 Flash | pass | pass | pass | pass | pass | pass | pass | pass |
| Gemini 3.5 Flash-Lite | pass | pass | pass | **fail** | pass | pass | pass | **fail** |
| Gemma 4 31B | pass | pass | pass | pass | pass | pass | pass | pass |
| Claude Sonnet 5.5 | pass | pass | pass | pass | pass | pass | pass | pass |
| Claude Haiku 5.5 | pass | pass | pass | pass | pass | pass | pass | pass |

</details>

**Findings**

1. **Detecting these leaks is easy for current models,** including the one with no suspicious line (pair 3). **The published static analyzer caught none of them.** It works: it flags task 001's leak when the same code uses `train_test_split`. But it models leakage relative to an explicit train/test split, so leaks inside `cross_val_score`, or ones that depend on what the data means, go unreported. [Full comparison](eval/static_analyzer_comparison.md).
2. **The hard part is trusting correct code.** Every failure was a false alarm, which is the error that makes developers ignore a review tool.
3. **The two false alarms share a cause: reasoning that doesn't follow the facts.**
   - On **004**, Flash-Lite flagged an honest forecast because a random forest can't extrapolate a trend. That's a fair point about the *model*, which the prompt rules out of scope, and the evaluation reports that weakness honestly. It also claimed the test folds were a few days long; they are 182 days.
   - On **008**, it first stated, correctly, that the churn rates come from last year's data, then concluded they were computed from this year's labels and called the script flawed. It recognised the suspicious line but lost track of which data it used.

Static rules are precise but narrow; LLMs cover context but raise false alarms. That trade-off is what the planned reviewer is built around.

The LLM results are single runs per model, so the scores are indicative rather than final (see [limitations](#limitations)).

---

## What building it taught me

Three problems in my own benchmark turned up while building it. Each was fixed, versioned and documented, because a benchmark is only useful if its labels are right.

| What happened | What it taught me | Fix |
|---|---|---|
| A model flagged one of my **"clean"** tasks, and it was right. Task 004 used daily temperature, which isn't known 90 days ahead. | Ground truth needs the same scrutiny as the models being tested. | Removed the feature from both twins (v2). |
| Two models failed task 004 by critiquing the **model choice**, not the evaluation. | An ambiguous prompt makes a benchmark measure the wrong thing. | Rewrote the prompt to define exactly what is in scope (v3). Claude Haiku went from fail to pass. |
| The scores in tasks 001/002 were **written by hand**. | Unmeasured numbers don't belong in a benchmark. | Every reported score is now produced by running the exact script. |

---

## Limitations

- **Synthetic data.** Every task runs on generated data, so the size of each effect is illustrative. Pair 3 is modelled on a real dataset whose published numbers show the same direction.
- **Single runs.** LLM outputs vary between runs. Repeated runs reported as pass rates are next on the roadmap.
- **Eight tasks.** That's enough to show a pattern, not to rank models with confidence.
- **Fold length in task 004.** Each test fold is 182 days, longer than the 90-day horizon, so its score is, if anything, slightly pessimistic (≈0.0 with `test_size=90`). It is never inflated, so the SOUND label holds.
- **Prompt sensitivity.** Results depend on wording. The prompt history is kept in each task's header.
- **Library versions.** Pairs 2 and 3 use random forests, whose exact scores shift slightly between scikit-learn versions. Reported scores were measured with scikit-learn 1.9.1 (pinned in `requirements.txt`). On other versions, pair 3's honest score can come out around 0.54 instead of 0.557; the conclusions don't change.

---

## Where this is going

The benchmark is step one. The goal is a reviewer that catches leakage with **fewer false alarms** than existing tools, built and evaluated against this benchmark and published baselines.

```mermaid
flowchart LR
    A["ML code"] --> B["Parse<br/>AST + data flow"]
    B --> C["Static rules"]
    B --> D["Trained classifier"]
    B --> E["LLM reviewer"]
    K[("Known pitfalls")] -.-> E
    C --> V{"Verify"}
    D --> V
    E --> V
    V --> R["Report:<br/>what, where, how to fix"]
```

- **Static rules** for the well-understood patterns: fast and almost never wrong.
- **A trained classifier** for variations rules don't anticipate (LightGBM baseline, then a fine-tuned code transformer).
- **An LLM reviewer** for leaks that need context, grounded with retrieved examples of known pitfalls.
- **A verification step** that must confirm a finding before it is reported. This targets false alarms directly, the weakness the benchmark exposed.

Planned outputs: a CLI, a GitHub Action that comments on pull requests, and a plugin that reviews agent-written code *before* it runs.

---

## Roadmap

- [x] Literature review and positioning against existing tools
- [x] Pure-noise experiment ([notebook](notebooks/leakage_on_pure_noise.ipynb))
- [x] Pair 1: feature selection before cross-validation
- [x] Pair 2: temporal leakage
- [x] Pair 3: group leakage
- [x] Pair 4: target-encoding leakage (false-alarm trap)
- [x] Published on Kaggle (5 models) and Hugging Face
- [ ] Repeated runs per task, reported as pass rates
- [x] Comparison with the published static analyzer [1] ([results](eval/static_analyzer_comparison.md))
- [x] Findings write-up ([Kaggle notebook](https://www.kaggle.com/code/hdxpert/five-llms-caught-every-leak-one-couldn-t-trust-co))
- [ ] Labeled training dataset (public sources plus generated leaky/clean pairs)
- [ ] Baseline classifier with experiment tracking, then a transformer classifier
- [ ] LLM reviewer with retrieval, plus the verification step
- [ ] CLI, GitHub Action and agent plugin

---

## Reproduce

```bash
git clone https://github.com/hammad-ml-dev/ml-leakage-guard.git
cd ml-leakage-guard
pip install -r requirements.txt
jupyter notebook notebooks/leakage_on_pure_noise.ipynb      # the pure-noise experiment
jupyter notebook notebooks/leakage_guard_findings.ipynb     # rebuilds every dataset and reruns all 8 tasks
```

The benchmark tasks run on [Kaggle Benchmarks](https://www.kaggle.com/benchmarks/hdxpert/ml-leakage-guard). Each file in [`tasks/`](tasks/) is a complete task: the script under review, the prompt, and the scoring rule. The same tasks, with explanations and fixes, are on [Hugging Face](https://huggingface.co/datasets/HammadDurrani/ml-leakage-guard):

```python
from datasets import load_dataset
tasks = load_dataset("HammadDurrani/ml-leakage-guard", split="test")
```

---

## Repository layout

```
ml-leakage-guard/
├── notebooks/          experiments, analysis and the charts in this README
├── tasks/              the 8 benchmark tasks (leaky / clean pairs)
├── eval/               baseline comparisons (static analyzer)
├── requirements.txt    pinned dependencies
└── LICENSE             MIT
```

Code for the reviewer itself (`src/`, `models/`) will be added as each component is built.

---

## References

1. C. Yang, R. A. Brower-Sinning, G. A. Lewis, C. Kästner. *Data Leakage in Notebooks: Static Detection and Better Processes.* ASE 2022. [arXiv:2209.03345](https://arxiv.org/abs/2209.03345)
2. S. Kapoor, A. Narayanan. *Leakage and the reproducibility crisis in machine-learning-based science.* Patterns, 2023. [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
3. X. Li et al. *The Silent Failures in Agentic Data Science.* 2026. [arXiv:2610.14115](https://arxiv.org/abs/2610.14115)
4. N. Datta, V. Miranda Soberanis. *Quantifying Methodological Inflation in Clinical Machine Learning: A Cross-Modality Audit of Subject-Level Leakage and Nested Feature Selection for Parkinson's Disease.* 2026. [arXiv:2611.14533](https://arxiv.org/abs/2611.14533)
5. S. Saeb et al. *The need to approximate the use-case in clinical machine learning.* GigaScience, 2017. [doi:10.1093/gigascience/gix019](https://doi.org/10.1093/gigascience/gix019)
6. scikit-learn developers. *Target Encoder* (User Guide: note on cross fitting and target leakage). [scikit-learn.org](https://scikit-learn.org/stable/modules/preprocessing.html#target-encoder)
7. D. Micci-Barreca. *A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems.* SIGKDD Explorations, 2001. [doi:10.1145/507533.507538](https://doi.org/10.1145/507533.507538)

---

## Contributing

If a leakage bug has ever burned you while looking fine at the time, I'd like to hear about it. Real cases make the benchmark more honest than anything I can invent. [Open an issue](https://github.com/hammad-ml-dev/ml-leakage-guard/issues).

## License

[MIT](LICENSE)

---

<div align="center">

**Hammad Durrani** · ML / AI Engineer · Islamabad, Pakistan

[Kaggle](https://www.kaggle.com/hdxpert) · [Hugging Face](https://huggingface.co/HammadDurrani) · [LinkedIn](https://www.linkedin.com/in/hammad-durrani-ai-ml) · [GitHub](https://github.com/hammad-ml-dev)

</div>
