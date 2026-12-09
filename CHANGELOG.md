# Changelog

Notable changes to the published code and results. Dates are YYYY-MM-DD.

## 2026-12-09: first release

- `resume-duplicate-leakage/`: experiment code E0–E19, the Kaggle notebook, the released benchmark (IDs and hashes),
  results, five-seed transformer predictions, `check_numbers.py`. A fresh download was verified against all
  13,224 benchmark documents.
- `resume-classifier-reevaluation/`: experiments and results. The dataset is rebuilt from public corpora by
  `data/build_dataset.py`; the rebuild was verified identical to the original file.
- `heritage-image-colorization/`: training and evaluation code, Kaggle notebooks, ONNX export, results, splits and
  training histories.
- `templates/`: IEEE conference (A4, Word) and TACL 2021 (LaTeX) templates, and a new-project skeleton.
- Repository tooling: guard script, pre-commit hooks, CI, `CODEOWNERS`, issue and pull-request templates.
