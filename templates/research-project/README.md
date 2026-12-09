# <Topic in plain words>

<!-- Name the folder after the topic (e.g. `speech-emotion-transfer/`), not the paper title: titles change.
     While the paper is under anonymous review, keep its title and acronym out of this README. -->

One paragraph: the question, the data, the main finding.

## Layout

| Path | Contents |
|---|---|
| `code/` | Experiment code: one script per experiment, with a docstring naming the experiment and its outputs |
| `data/` | `download_data.py` (fetches public data and checks it against released IDs or hashes) and `data/raw/` (gitignored) |
| `results/` | Measured outputs the paper's numbers come from (JSON/CSV, small arrays), plus `check_numbers.py` |
| `paper/` | Local only (gitignored): drafts, builders, templates, full outputs. See `paper/README_LOCAL.md`. |

## Experiments

| ID | Question | Script | Output |
|---|---|---|---|
| E1 | | `code/run_e1_....py` | `results/E1_....json` |

## Reproducing

```bash
pip install -r requirements.txt
python data/download_data.py
python code/run_e1_....py
cd results && python check_numbers.py
```

## Data and licences

For each dataset, give its source, licence, the date it was downloaded, and what this repository does and does not
redistribute.
