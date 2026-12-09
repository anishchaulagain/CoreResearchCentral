# Research code

Code, experiment scripts and measured results for my research papers, plus the paper templates I use. Each project
folder stands alone and has its own README with the steps to rerun the experiments.

## Projects

| Folder | Paper | Topic |
|---|---|---|
| [`resume-duplicate-leakage/`](resume-duplicate-leakage/) | Near-duplicate leakage in résumé-based occupation prediction (paper under review) | How much near-duplicate résumés in public corpora inflate scores for lexical, embedding and fine-tuned models; a de-duplicated benchmark; cross-corpus transfer |
| [`resume-classifier-reevaluation/`](resume-classifier-reevaluation/) | **RECKON**: Résumé Evaluation and Career Knowledge through Overlap-aware Nearest-Neighbour Analysis | Re-evaluation of a TF-IDF + *k*-NN résumé classifier under leak-free protocols |
| [`heritage-image-colorization/`](heritage-image-colorization/) | **TINGE**: Transfer-Learned Cross-Site Image Colorization of Nepali Heritage Monuments Using a Conditional GAN with U-Net Encoder–Decoder | cGAN + U-Net colorization, pre-trained on landscapes and fine-tuned on heritage photos, tested on monument sites unseen in training |

## Repository layout

```
<project>/                  one folder per research project, named by topic
  README.md                 question, experiments, how to reproduce, data and licences
  requirements.txt
  code/ (or kit/)           experiment code and Kaggle notebooks
  data/                     download / rebuild scripts (the data itself is never committed)
  results/                  measured outputs behind the paper's numbers (+ check_numbers.py)
  paper/                    local only, gitignored: drafts, builders, submissions
templates/                  IEEE and TACL paper templates, new-project skeleton
tools/check_repo.py         guard against committing papers, data, weights, personal data, secrets
.github/                    CI, CODEOWNERS, issue and pull-request templates
```

## What is included and what is not

Included:
- all experiment code: training, evaluation, statistics and figure scripts;
- the Kaggle notebooks and the helpers used to run them;
- the measured results (JSON/CSV tables, out-of-fold predictions, training histories) that the papers' numbers come from.

Not included:
- **The papers themselves.** They are kept in each project's gitignored `paper/` folder.
- **Third-party datasets.** Each project has a download script or instructions that fetch the data from its public
  source. `resume-duplicate-leakage/` also publishes record IDs and text hashes, so you can check that you got the same
  documents.
- **Anything containing personal data.** This covers raw résumé text and the near-duplicate annotation sheets.
- **Model weights and large prediction archives.** These exceed GitHub's file-size limits.

## Running

Most experiments ran in Kaggle notebooks (GPU T4 ×2) in Nov–Dec 2026. Fixed random seeds are set in every script.
Each project folder has a `requirements.txt` file.

Every commit and pull request runs the CI checks (`.github/workflows/checks.yml`):
- the repository guard;
- a lint check;
- each project's `results/check_numbers.py`, which recomputes the published headline numbers from the committed
  results.

Some helper scripts drive a live Kaggle session through its Jupyter proxy URL:
- `resume-duplicate-leakage/code/kaggle_remote.py`
- `heritage-image-colorization/tools/kjup.py`

They read that URL from a local `.env` file (`KAGGLE_GPU=...`), which is never committed. You don't need these helpers
to reproduce the results: the notebooks also run with Kaggle's **Save & Run All**.

## Contributing, security, licence

- How to add a project, and the repository rules: [CONTRIBUTING.md](CONTRIBUTING.md)
- To report exposed personal data or a secret privately: [SECURITY.md](SECURITY.md)
- Code and results are under the [MIT licence](LICENSE). Files in `templates/` belong to their publishers. Datasets
  keep their own licences; see each project's README.
- To cite this repository, use [CITATION.cff](CITATION.cff). Each paper's own citation is added to its project README
  once it is published.
