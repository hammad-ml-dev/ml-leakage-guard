# ml-leakage-guard

Finds the mistakes in ML code that don't crash, but quietly make a model look better than it is.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
![Status](https://img.shields.io/badge/status-early%20development-orange.svg)

---

## Why this exists

Here is a piece of code that runs without errors and reports a strong cross-validated score:

```python
selector = SelectKBest(f_classif, k=25)
X_top = selector.fit_transform(X, y)
scores = cross_val_score(LogisticRegression(), X_top, y, cv=5)
```

The score is wrong. The feature selector saw every row, including the rows that later serve as validation folds, so the model is graded on data that helped build it. Run the same code on pure noise and it will still report a decent score.

![On pure noise, the leaky pipeline's ROC-AUC climbs from 0.68 to 0.89 as more features are added, while the correct pipeline stays near 0.5](notebooks/leakage_vs_features.png)

*Same data (pure random noise), same model. Orange selects features before cross-validation; blue selects them inside it. Mean of 5 seeds, shaded band = one standard deviation. From [this notebook](notebooks/leakage_on_pure_noise.ipynb).*

Nothing in the output tells you. That is the whole problem with leakage: the bug shows up as *good news*.

It is also far more common than most people assume. A static analysis of over 100,000 public notebooks flagged leakage in close to 30% of them [1]. A survey of the scientific literature found it behind reproducibility failures in 294 papers across 17 fields [2]. And a study from this year found that roughly half of ML pipelines written by AI coding agents contain at least one silent failure [3]. That last number is the one that worries me most, because the volume of ML code written by agents is only going up.

## What's already out there, and what isn't

This isn't an empty field. There are solid static analyzers for the classic cases (preprocessing before the split, train/test overlap, tuning on the test set) [1], an IDE extension built on top of them, and newer LLM-based linters.

Reading through that work, three gaps kept coming up:

1. **False alarms.** The LLM-based tools I found report precision in the low-to-mid 60s. When a third of warnings are wrong, people stop reading the warnings.
2. **Leakage that needs context.** Whether a feature is available at prediction time, or whether two rows belong to the same patient, depends on what the data *means*. Rule-based tools can't see that.
3. **Agents.** Some agent frameworks ship their own leakage checks, and their pipelines still leak [3].

This project is aimed at those three gaps. It's not trying to replace the static tools. It builds on them.

## How it works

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

- **Static rules** handle the well-understood patterns. They're fast and almost never wrong.
- **A trained classifier** handles variations the rules don't anticipate. It starts as a LightGBM model on code features and moves to a fine-tuned code transformer.
- **An LLM reviewer** handles the cases that need context. It retrieves relevant examples from a curated set of known pitfalls before it judges anything.
- **A verification step** has to confirm a finding before it reaches the user. This is the part aimed squarely at false alarms.

The output is meant to be usable in three places: a command-line tool, a GitHub Action that comments on pull requests, and a plugin that reviews code inside a coding agent *before* it runs.

## What it checks for

Starting with the categories that show up most in the research and that cause the most damage:

- preprocessing fit on the full dataset (scaling, imputation, encoding)
- feature selection done before cross-validation
- duplicated or augmented rows ending up on both sides of a split
- repeated tuning against the test set
- features that are derived from the target
- random splits on time-ordered data, or future information in features
- the same entity (patient, user, device) in both train and test

## How it will be evaluated

The claim I want to be able to make is simple: *on the same public data other researchers use, this catches more real problems and raises fewer false alarms.* So:

- evaluation runs on published, labeled benchmarks, so the numbers can be compared directly with prior work
- every flawed example is paired with a correct version, so the false-alarm rate is measured, not guessed
- a held-out set is kept aside from the start and never touched during development

Results are added to this README only once they're measured and reproducible. See [Experiments so far](#experiments-so-far).

## Status

Early. Here's where things stand:

- [x] Literature review and scoping
- [x] First benchmark task (feature selection before CV)
- [x] Clean twin task, so false alarms are measured
- [x] Published as a Kaggle benchmark, tested on 5 models
- [x] Second pair: temporal leakage (shuffled K-Fold vs TimeSeriesSplit)
- [x] Third pair: group leakage (StratifiedKFold vs StratifiedGroupKFold)
- [ ] Fourth pair: target-encoding leakage
- [ ] Repeat runs per task, reported as pass rates
- [ ] Reproduce the published static-analysis baseline
- [ ] Labeled dataset: public sources plus generated leaky/clean pairs
- [ ] Baseline classifier, with experiment tracking
- [ ] Transformer-based classifier
- [ ] LLM reviewer with retrieval
- [ ] Verification step
- [ ] CLI and GitHub Action
- [ ] Agent plugin
- [ ] Full evaluation write-up

Datasets and trained models will be published on Hugging Face as they're ready.

## Layout

```
notebooks/        experiments and analysis
tasks/            leaky / clean code pairs used for evaluation
src/              the package itself (added as components are built)
models/           training code and configs
eval/             evaluation scripts and baseline comparisons
requirements.txt  pinned dependencies
```

## Experiments so far

**[A model that scores 0.93 on pure noise](notebooks/leakage_on_pure_noise.ipynb)**: selecting features before cross-validation, run on data with no signal at all. The leaky pipeline averaged 0.90 ROC-AUC across 20 random datasets (never below 0.86); the corrected pipeline averaged 0.50. The bias grows with the number of features, from 0.68 at 100 features to 0.89 at 8,000.

**[Kaggle benchmark: ML Leakage Guard](https://www.kaggle.com/benchmarks/hdxpert/ml-leakage-guard)**: three leaky/clean pairs, run on five models. Every reported score in the task scripts was measured by running that exact script on synthetic data.

![Results grid: all five models pass every task except Gemini 3.5 Flash-Lite, which fails clean task 004](notebooks/model_results.png)

<details>
<summary>Results as a table</summary>

| Model | 001 leaky | 002 clean | 003 leaky | 004 clean | 005 leaky | 006 clean |
|---|---|---|---|---|---|---|
| Gemini 3.8 Flash | pass | pass | pass | pass | pass | pass |
| Gemini 3.5 Flash-Lite | pass | pass | pass | **fail** | pass | pass |
| Gemma 4 31B | pass | pass | pass | pass | pass | pass |
| Claude Sonnet 5.5 | pass | pass | pass | pass | pass | pass |
| Claude Haiku 5.5 | pass | pass | pass | pass | pass | pass |

</details>

Leaky tasks should be judged FLAWED, clean tasks SOUND.

![For each pair, the leaky split reports a strong score (0.934, 0.958, 0.999) and the correct split shows the honest one (0.462, -1.455, 0.557)](notebooks/leaky_vs_honest_scores.png)

- **Pair 1** (feature selection before CV): on pure noise the leaky script reports ROC-AUC 0.934 and the clean twin 0.462.
- **Pair 2** (temporal leakage): a sales forecast evaluated with shuffled K-Fold reports R² 0.958; the same model with forward-only `TimeSeriesSplit` gets −1.455.
- **Pair 3** (group leakage): a Parkinson's voice screen with 6 recordings per person. Splitting recordings with `StratifiedKFold` reports ROC-AUC 0.999; keeping each person in one fold with `StratifiedGroupKFold` gives 0.557. Over 10 random datasets: 1.00 vs 0.53 on average. Modelled on the UCI Parkinson's voice data, where a 2026 audit measured 0.892 record-wise vs 0.693–0.780 subject-wise [4]; Saeb et al. described the same pattern in clinical ML [5]. The leaky code has no obviously wrong line; spotting it means reasoning about what the rows are.

**What it shows so far.** Every model catches all three leaks, including group leakage, where nothing in the code looks wrong. The one miss is a false alarm on a clean script: Flash-Lite flagged task 004 because a random forest can't extrapolate a time trend. That's a fair point about the model, but the prompt rules it out of scope, and the evaluation reports that weakness honestly rather than hiding it. It also claimed the test folds were only a few days long; they're 182 days. So far, spotting leaks is easy for current models, even when the leak lives in what the data means. The harder part is not flagging honest work with a poor score.

**Things we found and fixed along the way:**

- *A hidden leak in our own clean task.* Task 004 first used daily temperature as a feature. Real temperatures 90 days ahead aren't known at forecast time, so the "clean" twin wasn't clean. Gemini flagged it, correctly. Temperature was removed from both tasks (v2).
- *An ambiguous prompt.* Under the first prompt, two models failed task 004 by critiquing the model choice rather than the evaluation. The prompt now asks only whether the reported score is an honest estimate (v3). Claude Haiku 5.5 went from fail to pass; Flash-Lite still fails.
- *Unmeasured scores.* The scores in tasks 001 and 002 were originally written by hand. They're now measured by running the scripts.

**Known limitation.** In task 004 each test fold is 182 days, longer than the 90-day forecast horizon, so its score is, if anything, slightly pessimistic (≈0.0 with `test_size=90`). It's never inflated, so the SOUND label holds.

To reproduce the noise experiment:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/leakage_on_pure_noise.ipynb
```

## References

1. C. Yang, R. A. Brower-Sinning, G. A. Lewis, C. Kästner. *Data Leakage in Notebooks: Static Detection and Better Processes.* ASE 2022. [arXiv:2209.03345](https://arxiv.org/abs/2209.03345)
2. S. Kapoor, A. Narayanan. *Leakage and the reproducibility crisis in machine-learning-based science.* Patterns, 2023. [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
3. X. Li et al. *The Silent Failures in Agentic Data Science.* 2026. [arXiv:2610.14115](https://arxiv.org/abs/2610.14115)
4. N. Datta, V. Miranda Soberanis. *Quantifying Methodological Inflation in Clinical Machine Learning: A Cross-Modality Audit of Subject-Level Leakage and Nested Feature Selection for Parkinson's Disease.* 2026. [arXiv:2611.14533](https://arxiv.org/abs/2611.14533)
5. S. Saeb et al. *The need to approximate the use-case in clinical machine learning.* GigaScience, 2017. [doi:10.1093/gigascience/gix019](https://doi.org/10.1093/gigascience/gix019)

## Contributing

If you've been burned by a leakage bug that looked fine at the time, I'd like to hear about it. Real cases make the evaluation more honest than anything I can invent. Open an issue.

## License

MIT

---

Built by **Hammad Durrani** · [Kaggle](https://www.kaggle.com/hdxpert) · [Hugging Face](https://huggingface.co/HammadDurrani) · [LinkedIn](https://www.linkedin.com/in/hammad-durrani-ai-ml)
