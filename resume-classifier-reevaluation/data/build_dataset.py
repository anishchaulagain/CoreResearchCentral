"""Rebuild RECKON's 1,432-résumé dataset (original_merged_1432.csv) from the two public corpora.

usage: python build_dataset.py [raw_dir] [out_csv]
       raw_dir  folder with kaggle_updated_962.csv and livecareer.parquet
                (default: ../../resume-duplicate-leakage/data/raw, filled by resume-duplicate-leakage/data/download_data.py)
       out_csv  default: original_merged_1432.csv beside this script

The dataset is every Kaggle-962 résumé (Kaggle gauravduttakiit/resume-dataset) plus 470 LiveCareer résumés
(Hugging Face opensporks/resumes), in the exact order recorded in records.csv. Order matters because the original
protocol uses a random 80/20 split of the rows. Labels are the corpora's own Category values.
"""
import os, sys, hashlib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "resume-duplicate-leakage", "data", "raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "original_merged_1432.csv")

src = {"kaggle": pd.read_csv(os.path.join(RAW, "kaggle_updated_962.csv"))[["Category", "Resume"]],
       "livecareer": pd.read_parquet(os.path.join(RAW, "livecareer.parquet")).rename(columns={"Resume_str": "Resume"})[["Category", "Resume"]]}
rec = pd.read_csv(os.path.join(HERE, "records.csv")).sort_values("position")
d = pd.DataFrame([src[s].iloc[i] for s, i in zip(rec.source, rec.row_id)]).reset_index(drop=True)
d.to_csv(OUT, index=False)
digest = hashlib.md5(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()
print(f"wrote {OUT}: {len(d)} rows, {d.Category.nunique()} labels, content hash {digest}")
