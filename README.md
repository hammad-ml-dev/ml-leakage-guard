# ML Leakage Guard 🛡️

**Catching silent ML mistakes that make models look better than they really are.**

## The problem
Some ML mistakes don't crash your code. They quietly inflate your scores.
The most common one is **data leakage**: information from test data sneaks into training,
so a model looks great in evaluation and then fails in the real world.

Research has found leakage in nearly 30% of 100,000+ public notebooks
([Yang et al., 2022](https://arxiv.org/abs/2209.03345)), and in 2026, a study found that about
half of pipelines written by AI agents contain at least one silent failure
([Li et al., 2026](https://arxiv.org/abs/2610.14115)).

## What this project does
An open-source guard that detects these mistakes in ML code, built and evaluated step by step:
- Models trained to recognize leaky vs. clean ML code (classic ML → deep learning → small LLM)
- Evaluation against published public benchmarks (precision, recall, false alarms)
- Usable as a Python package, a coding-agent plugin, and a GitHub Action

## Status
🚧 Work in progress, started December 2026.

## Author
**Hammad Durrani**, ML Engineer
[Kaggle](https://www.kaggle.com/hdxpert) · [Hugging Face](https://huggingface.co/) · [LinkedIn](#)
