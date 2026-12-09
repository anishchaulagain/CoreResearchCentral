# RECKON: Résumé Evaluation and Career Knowledge through Overlap-aware Nearest-Neighbour Analysis

RECKON re-evaluates a TF-IDF + *k*-NN résumé classifier from a 2024 course project on that project's own
1,432-résumé dataset. More than half of its records are exact copies of other records. Under the original random
80/20 split, 65% of test résumés have a copy in the training set. This folder compares three protocols:
1. the original split, with the vectoriser fitted on all data;
2. the original split, with a train-only vectoriser;
3. de-duplicated stratified 5-fold CV.

The comparison covers five TF-IDF classifiers, a *k* sweep and several smaller follow-up checks. Everything runs on a
CPU in a few minutes.

## Layout

| Path | Contents |
|---|---|
| `data/records.csv` | The dataset as row references into two public corpora (position, source, row id). No résumé text. |
| `data/build_dataset.py` | Rebuilds `original_merged_1432.csv` from those corpora |
| `run_experiments.py` | Dataset statistics, reproduction of the original protocol, three protocols × five models, *k* sweep, per-field and per-source analysis |
| `run_extra.py` | X1 20 repeated splits; X2 Kaggle-only tutorial setting; X3 feature ablation; X4 bootstrap CIs and exact McNemar test; X5 learning curve |
| `make_figs.py` | Figures from `results/` |
| `results/` | The measured outputs that the paper's numbers come from |

## Reproducing

```bash
pip install -r requirements.txt
python ../resume-duplicate-leakage/data/download_data.py   # fetches Kaggle-962 and LiveCareer (and three more corpora)
python data/build_dataset.py              # -> data/original_merged_1432.csv
python run_experiments.py data/original_merged_1432.csv out
python run_extra.py       data/original_merged_1432.csv out
python make_figs.py out
```

`build_dataset.py` prints a content hash. Here is the full check:
- The original file's hash is `500cf1c86345805e525cedd5e266c300`.
- The rebuilt file matched the original exactly.
- Rerunning `run_experiments.py` on it reproduced `results/summary.json` exactly.

## Data

The dataset is the full Kaggle "Resume Dataset" by Gaurav Dutta (`UpdatedResumeDataSet.csv`, 962 rows) plus 470
LiveCareer résumés (Hugging Face `opensporks/resumes`). Each record keeps its corpus's own label. Both corpora keep
their own licences, and this repository contains none of their text.
