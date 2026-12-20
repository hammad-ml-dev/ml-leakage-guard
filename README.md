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

**[Kaggle benchmark: ML Leakage Guard](https://www.kaggle.com/benchmarks/hdxpert/ml-leakage-guard)**: the leaky script (task 001) and its clean twin (task 002), run on five models.

| Model | Task 001 (leaky → FLAWED) | Task 002 (clean → SOUND) |
|---|---|---|
| Gemini 3.8 Flash | pass | pass |
| Gemini 3.5 Flash-Lite | pass | pass |
| Gemma 4 31B | pass | pass |
| Claude Sonnet 5.5 | pass | pass |
| Claude Haiku 5.5 | pass | pass |

Every model passes both tasks. That's a ceiling effect: textbook leakage is easy for current models, so this version confirms the evaluation setup works but doesn't yet separate models. The next tasks target subtler cases (temporal, group and target-encoding leakage, and leaks spread across longer pipelines).

To reproduce the noise experiment:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/leakage_on_pure_noise.ipynb
```

## References

1. C. Yang, R. A. Brower-Sinning, G. A. Lewis, C. Kästner. *Data Leakage in Notebooks: Static Detection and Better Processes.* ASE 2022. [arXiv:2209.03345](https://arxiv.org/abs/2209.03345)
2. S. Kapoor, A. Narayanan. *Leakage and the reproducibility crisis in machine-learning-based science.* Patterns, 2023. [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
3. X. Li et al. *The Silent Failures in Agentic Data Science.* 2026. [arXiv:2610.14115](https://arxiv.org/abs/2610.14115)

## Contributing

If you've been burned by a leakage bug that looked fine at the time, I'd like to hear about it. Real cases make the evaluation more honest than anything I can invent. Open an issue.

## License

MIT

---

Built by **Hammad Durrani** · [Kaggle](https://www.kaggle.com/hdxpert) · [Hugging Face](https://huggingface.co/HammadDurrani) · [LinkedIn](https://www.linkedin.com/in/hammad-durrani-ai-ml)
