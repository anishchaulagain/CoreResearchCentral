# Near-duplicate leakage in résumé-based occupation prediction

Public résumé corpora contain many exact and near-duplicate résumés. Duplicates that land on both sides of a
train/test split inflate reported scores. This folder holds everything used to:
- measure that inflation for lexical, embedding and fine-tuned transformer models;
- build a de-duplicated benchmark of 13,224 résumés in 46 fields from three public corpora;
- test transfer between corpora and to two independent corpora.

## Layout

| Path | Contents |
|---|---|
| `data/download_data.py` | Downloads the five public corpora and checks them against the released benchmark |
| `benchmark/` | The released benchmark: one row per document with source, original row id, MD5 of the normalised text, label and CV fold (`benchmark_documents.csv`), every raw label → field mapping with drop reasons (`label_mapping.csv`), source file sizes and MD5s (`source_files.csv`). No résumé text. |
| `code/` | All experiment code (see the table below) and the Kaggle notebook |
| `scripts/01_audit.py` | First local duplicate audit (superseded by `run_full.py`, kept for completeness) |
| `annotation/` | Scripts for the blind two-annotator validation of the near-duplicate detector. The annotation sheets are **not** included because they contain résumé text. |
| `figures/make_figs.py` | Figures from the result tables |
| `results/` | Measured outputs: JSON summaries, `tables/` (per-fold CSVs), `oof/` (out-of-fold predictions on the clean benchmark), `multiseed/` (five-seed transformer predictions) |
| `results/check_numbers.py` | Recomputes the headline numbers from `results/` alone, in about 1 minute on a CPU |

## Experiments

| ID | Question | Script |
|---|---|---|
| E0 | Exact and near-duplicate audit within and across corpora | `run_full.py` |
| E2 | *k*-NN sensitivity (*k*, metric, weighting) | `run_full.py` |
| E3 / E7 | Main benchmark (lexical, embedding, fine-tuned), bootstrap CIs, exact McNemar tests | `run_full.py` |
| E4 | Duplicate inflation: duplicate-laden ("dirty") vs. de-duplicated ("clean") protocol | `run_full.py` |
| E5 | Cross-corpus transfer | `run_full.py` |
| E6 | Transfer to LLM-generated résumés | `run_full.py` |
| E8 | Error analysis, learning curves, explanations | `run_full.py` |
| E10 | Job-title and field-name shortcut masking | `run_e10_title_leakage.py` |
| E11 | Lexical divergence (JSD, OOV) between corpora | `run_nlp_extras.py` |
| E12 | Inflation for embeddings and fine-tuned transformers | `run_nlp_extras.py`, `ft_worker.py` |
| E13 | Accuracy by document length | `run_nlp_extras.py` |
| E14 | Same-size control and de-duplication threshold sweep (0.80–0.95, exact only) | `run_e14_robustness.py` |
| E15 | Second detector (MinHash word 5-gram Jaccard), union de-duplication, cross-corpus CIs | `run_e15_revision.py` |
| E16 | Detector validation: annotation sample, transitive chaining, greedy de-duplication, band counts | `run_e16_validation.py`, `run_e16_band_counts.py`, `annotation/` |
| E17 | Personal-data scan of the corpora (counts only) | `run_e17_pii_scan.py` |
| E18 | Transfer to two independent corpora (Djinni, JT-2020) | `run_e18_fetch_external.py`, `run_e18_transfer.py` |
| E19 | Inflation over five different fold splits | `run_e19_repeated_cv.py` |
| — | Five training seeds (13, 7, 42, 1, 2) for both transformers, both protocols | `launch_multiseed.py`, `launch_multiseed2.py`, `ft_worker.py` |
| — | Released benchmark files | `make_release.py` |

E1 reproduces an earlier course-project pipeline. The paper does not use it, and it is skipped unless
`original_merged_1432.csv` is in the data folder. You can build that file with `../resume-classifier-reevaluation/data/build_dataset.py`.

## Reproducing

```bash
pip install -r requirements.txt
python data/download_data.py              # about 160 MB into data/raw/, then checks every benchmark document
```

The last line of the download output should read `benchmark documents found unchanged: 13,224 / 13,224`.
The four Hugging Face corpora download without an account. The Kaggle corpus needs a free Kaggle API token in
`~/.kaggle/kaggle.json`; alternatively, save `UpdatedResumeDataSet.csv` by hand as `data/raw/kaggle_updated_962.csv`.
The script prints these instructions if the download fails. A fresh download on 2026-12-09 matched all 13,224 documents.

**Main run (E0–E8, E10–E13): Kaggle, GPU T4 ×2.**
1. Upload `data/raw/` as a private Kaggle dataset.
2. Import `code/nirnaya_research.ipynb` and attach the dataset.
3. Click **Save & Run All**.

The notebook runs `run_full.py`, `run_e10_title_leakage.py` and `run_nlp_extras.py`. Fine-tuning folds are
checkpointed, so a restarted session resumes.

To run the same code locally instead:

```bash
cd code
NIRNAYA_DATA=../data/raw NIRNAYA_OUT=../out python run_full.py
NIRNAYA_DATA=../data/raw NIRNAYA_OUT=../out python run_e10_title_leakage.py
NIRNAYA_DATA=../data/raw NIRNAYA_OUT=../out python run_nlp_extras.py
```

For a 5-minute smoke test, set `QUICK = True` at the top of `run_full.py`.

**Revision experiments (E14–E19, extra seeds).** These read the main run's outputs, mainly
`tables/clean_benchmark_index.csv`, which is also included in `results/tables/`. To reuse the published one:

```bash
cd code
NIRNAYA_DATA=../data/raw NIRNAYA_OUT=../results python run_e19_repeated_cv.py
```

Use the same pattern for `run_e14_robustness.py`, `run_e15_revision.py`, `run_e16_validation.py` and
`run_e16_band_counts.py`. `run_e17_pii_scan.py` takes `<data/raw dir> <out json>`. `run_e18_fetch_external.py`
downloads the two external corpora before `run_e18_transfer.py` runs.

**Checking the paper's numbers without rerunning anything:**

```bash
cd results && python check_numbers.py
```

## Notes

- Fixed seeds everywhere:
  - 42 for the main splits and hyper-parameter search;
  - split seeds 42, 1, 2, 3, 4 for E19;
  - training seeds 13, 7, 42, 1, 2 for the transformers.
- The near-duplicate threshold is a word TF-IDF cosine of 0.90. The paper's E14 threshold numbers come from an fp32
  re-run; the GPU fp16 run differed by one borderline pair.
- In `results/oof/` and `tables/E3_benchmark.csv`, the fine-tuned rows are the first seed-42 run. The paper reports
  the five-seed means in `results/multiseed/` (recomputed by `check_numbers.py`).
- `kaggle_remote.py`, `sync_results.py`, `launch_chain.py`, `prestart_dirty_ft.py`, `ft_worker_patched.py` and
  `upload_round2.sh` operate a live Kaggle session. They read its proxy URL from a local `.env` file that is never
  committed. You do not need them to reproduce the results.
- `nirnaya` in file and variable names is an internal project name.
- **Licences and data.** The five corpora and the two external corpora keep their own licences. This repository
  redistributes none of their text. JT-2020 has no licence file and was used for evaluation only.
