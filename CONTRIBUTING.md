# Contributing

This repository stores the code and measured results of finished or submitted research. The papers themselves stay
local. These rules keep every project reproducible and keep personal data and unpublished papers out of git.

## Workflow

1. Branch from `main`: `git switch -c <project>/<short-topic>`, e.g. `heritage-image-colorization/fid-eval`.
2. Make the change, then run the checks below.
3. Open a pull request. CI must pass, and `CODEOWNERS` requests the review.
4. Squash-merge into `main`.

## Checks

```bash
pip install pre-commit && pre-commit install   # runs the checks on every commit
pre-commit run --all-files                     # or run them by hand
```

| Check | What it catches |
|---|---|
| `tools/check_repo.py` | papers or documents outside `templates/`; data, weights and archives; files over 5 MB; annotation sheets; notebooks with outputs; e-mail addresses in data files; tokens and Kaggle proxy URLs |
| `ruff check` | syntax errors and undefined names (`pyproject.toml`) |
| `*/results/check_numbers.py` | recomputes each project's headline numbers from its committed results (CI) |

## Adding a research project

1. Copy `templates/research-project/` to a new top-level folder. Name it after the **topic**
   (`speech-emotion-transfer/`), not the paper title: titles change during review.
2. Put experiment code in `code/`, one script per experiment, each with a docstring and fixed seeds.
3. Add `data/download_data.py`. It fetches public data from the source and checks it against IDs or hashes you
   publish. Never commit the data itself.
4. Commit the measured outputs the paper's numbers come from to `results/`: JSON/CSV and small arrays. Add a
   `check_numbers.py` that recomputes the headline numbers from them in under a minute.
5. Keep the paper in the project's `paper/` folder. It is gitignored. Put a `README_LOCAL.md` in it with the rebuild
   commands.
6. Add the project to the table in the root `README.md`.

## Rules

- **No papers in git.** Drafts, submissions and camera-ready files live in `<project>/paper/`. Only publisher
  templates go in `templates/`.
- **No personal data.** Do not commit raw text from people (résumés, posts, interviews), annotation sheets, or
  outputs that quote them. Publish IDs, hashes and aggregate numbers instead.
- **No third-party datasets or weights.** Link to the source and verify against hashes. Put large weights of your own
  in a GitHub release.
- **No secrets.** `.env` holds Kaggle proxy URLs and tokens. It is gitignored and must stay that way.
- **Anonymous review.** While a paper is under double-blind review, keep its title and acronym out of public files,
  and don't link this repository from the submission.
- **Numbers come from code.** Every number in a README must come from a committed result file or a script.
