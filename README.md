# Research code

Code, experiment scripts and measured results for three papers. Each folder stands alone and has its own README
with the steps to rerun the experiments.

| Folder | Paper | Topic |
|---|---|---|
| [`resume-duplicate-leakage/`](resume-duplicate-leakage/) | Near-duplicate leakage in résumé-based occupation prediction (paper under review) | How much near-duplicate résumés in public corpora inflate scores for lexical, embedding and fine-tuned models; a de-duplicated benchmark; cross-corpus transfer |
| [`resume-classifier-reevaluation/`](resume-classifier-reevaluation/) | **RECKON**: Résumé Evaluation and Career Knowledge through Overlap-aware Nearest-Neighbour Analysis | Re-evaluation of a TF-IDF + *k*-NN résumé classifier under leak-free protocols |
| [`heritage-image-colorization/`](heritage-image-colorization/) | **TINGE**: Transfer-Learned Cross-Site Image Colorization of Nepali Heritage Monuments Using a Conditional GAN with U-Net Encoder–Decoder | cGAN + U-Net colorization, pre-trained on landscapes and fine-tuned on heritage photos, tested on monument sites unseen in training |

## What is included and what is not

Included:
- all experiment code: training, evaluation, statistics and figure scripts;
- the Kaggle notebooks and the helpers used to run them;
- the measured results (JSON/CSV tables, out-of-fold predictions, training histories) that the papers' numbers come from.

Not included:
- **The papers themselves.**
- **Third-party datasets.** Each project has a download script or instructions that fetch the data from its public
  source. `resume-duplicate-leakage/` also publishes record IDs and text hashes, so you can check that you got the same documents.
- **Anything containing personal data.** This covers raw résumé text and the near-duplicate annotation sheets.
- **Model weights and large prediction archives.** These exceed GitHub's file-size limits.

## Running

Most experiments ran in Kaggle notebooks (GPU T4 ×2) in Nov–Dec 2026. Fixed random seeds are set in every script.
Each project folder has a `requirements.txt` file.

Some helper scripts drive a live Kaggle session through its Jupyter proxy URL:
- `resume-duplicate-leakage/code/kaggle_remote.py`
- `heritage-image-colorization/tools/kjup.py`

They read that URL from a local `.env` file (`KAGGLE_GPU=...`), which is never committed. You don't need these helpers
to reproduce the results: the notebooks also run with Kaggle's **Save & Run All**.
