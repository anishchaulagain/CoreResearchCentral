"""Build the reproducibility package (no résumé text is written).
usage: python make_release.py <data/raw dir> <results dir> <out dir>
Writes: benchmark_documents.csv (source, original row id, MD5 of normalised text, label, cv fold),
        label_mapping.csv (every raw label of every corpus -> benchmark field or dropped, with reason),
        source_files.csv (file name, size, MD5, download date)."""
import os, re, sys, json, hashlib, datetime
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
RAW, RES, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "run_full.py"), encoding="utf-8").read()
exec(src[src.index("KAGGLE_MAP = {"):src.index("SYNTH_MAP = {")])
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()

files = {"kaggle": f"{RAW}/kaggle_updated_962.csv", "livecareer": f"{RAW}/livecareer/part0.parquet", "resumeatlas": f"{RAW}/resumeatlas/part0.parquet"}
k = pd.read_csv(files["kaggle"]); lc = pd.read_parquet(files["livecareer"]); ra = pd.read_parquet(files["resumeatlas"])
raw = pd.concat([pd.DataFrame({"source": "kaggle", "row_id": np.arange(len(k)), "label_raw": k.Category, "text": k.Resume}),
                 pd.DataFrame({"source": "livecareer", "row_id": np.arange(len(lc)), "label_raw": lc.Category, "text": lc.Resume_str}),
                 pd.DataFrame({"source": "resumeatlas", "row_id": np.arange(len(ra)), "label_raw": ra.Category, "text": ra.Text})], ignore_index=True)
raw["h"] = raw.text.map(lambda t: md5(norm(t)))

# ---- benchmark documents: the clean index lists one representative per duplicate group (source, label, hash) ----
idx = pd.read_csv(f"{RES}/tables/clean_benchmark_index.csv")
first_row = raw.drop_duplicates(["source", "h"]).set_index(["source", "h"]).row_id
idx["row_id"] = [int(first_row.loc[(s, h)]) for s, h in zip(idx.source, idx.h)]
FIELDS = sorted(idx.label.unique()); y = np.array([FIELDS.index(l) for l in idx.label])
fold = np.empty(len(idx), int)
for fi, (_, tst) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(idx, y)): fold[tst] = fi
idx["cv_fold"] = fold
idx.rename(columns={"h": "md5_normalised_text"})[["source", "row_id", "label_raw", "label", "md5_normalised_text", "cv_fold"]] \
   .to_csv(f"{OUT}/benchmark_documents.csv", index=False)

# ---- label mapping: every raw label -> field, with the reason for any drop ----
BS = json.load(open(f"{RES}/benchmark_stats.json"))
small = set(BS.get("dropped_small_fields", {}))
rows = []
for s, labels in [("kaggle", sorted(k.Category.unique())), ("livecareer", sorted(lc.Category.unique())), ("resumeatlas", sorted(ra.Category.unique()))]:
    for l in labels:
        f = KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l
        if f is None: status = "dropped: no matching ResumeAtlas field"
        elif f in small: status = "dropped: fewer than 20 unique résumés after de-duplication"
        elif f in FIELDS: status = "kept"
        else: status = "dropped: removed during de-duplication"
        rows.append({"source": s, "raw_label": l, "benchmark_field": f or "", "status": status,
                     "raw_records": int((raw.source.eq(s) & raw.label_raw.eq(l)).sum()),
                     "benchmark_documents": int((idx.source.eq(s) & idx.label_raw.eq(l)).sum())})
pd.DataFrame(rows).to_csv(f"{OUT}/label_mapping.csv", index=False)

# ---- source files: size, MD5 and local download date ----
allf = dict(files, inferenceprince=f"{RAW}/inferenceprince/part0.parquet", synthetic_llm=f"{RAW}/azharali/part0.parquet")
sf = []
for s, p in allf.items():
    b = open(p, "rb").read()
    sf.append({"corpus": s, "file": os.path.relpath(p, RAW).replace("\\", "/"), "bytes": len(b), "md5": hashlib.md5(b).hexdigest(),
               "downloaded": datetime.date.fromtimestamp(os.path.getmtime(p)).isoformat()})
pd.DataFrame(sf).to_csv(f"{OUT}/source_files.csv", index=False)
print("benchmark documents", len(idx), "| fields", len(FIELDS), "| label rows", len(rows),
      "| kept", sum(r["status"] == "kept" for r in rows), "| fold sizes", np.bincount(fold).tolist())
