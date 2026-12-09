#!/bin/sh
# upload everything the round-2 revision runs need to a fresh Kaggle session (run from kaggle/)
export KAGGLE_ENV_KEY=KAGGLE_GPU PYTHONIOENCODING=utf8 PYTHONUTF8=1
R=kaggle_results/nirnaya_outputs
up() { timeout 900 python -u kaggle_remote.py upload "$1" "$2" | tail -1; }
up ../data/raw/livecareer/part0.parquet dup_rev/data/livecareer.parquet
up ../data/raw/resumeatlas/part0.parquet dup_rev/data/resumeatlas.parquet
up run_full.py dup_rev/run_full.py
up $R/tables/clean_benchmark_index.csv dup_rev/out/tables/clean_benchmark_index.csv
up run_e14_robustness.py dup_rev/run_e14_robustness.py
up run_e19_repeated_cv.py dup_rev/run_e19_repeated_cv.py
up launch_multiseed2.py dup_rev/launch_multiseed2.py
up $R/finetune/ft_worker.py dup_rev/ft_worker.py
up $R/finetune/shared.pkl dup_rev/clean_shared.pkl
up $R/finetune_dirty/shared.pkl dup_rev/dirty_shared.pkl
