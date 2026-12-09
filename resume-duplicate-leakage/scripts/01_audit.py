"""Step 1 - corpus audit: load every source, normalise text, measure exact and
near-duplicates within and across corpora. Writes data/processed/all_sources.parquet
and results/audit.json.  Run with: python -I 01_audit.py"""
import json, re, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RES = ROOT / "data/raw", ROOT / "data/processed", ROOT / "results"
PROC.mkdir(parents=True, exist_ok=True); RES.mkdir(exist_ok=True)

def norm(t):
    t = str(t).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

frames = []
k = pd.read_csv(RAW / "kaggle_updated_962.csv"); frames.append(pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}))
lc = pd.read_parquet(RAW / "livecareer/part0.parquet"); frames.append(pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}))
ra = pd.read_parquet(RAW / "resumeatlas/part0.parquet"); frames.append(pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text}))
ip = pd.read_parquet(RAW / "inferenceprince/part0.parquet")
frames.append(pd.DataFrame({"source": "inferenceprince", "label_raw": ip.instruction.str.extract(r"for a (.+) Job")[0], "text": ip.Resume_test}))
az = pd.read_parquet(RAW / "azharali/part0.parquet"); frames.append(pd.DataFrame({"source": "synthetic_llm", "label_raw": az.Role, "text": az.Resume}))
orig = pd.read_csv(RAW / "original_merged_1432.csv"); frames.append(pd.DataFrame({"source": "original1432", "label_raw": orig.Category, "text": orig.Resume}))

df = pd.concat(frames, ignore_index=True)
df["norm"] = df.text.map(norm)
df = df[df.norm.str.len() > 200].reset_index(drop=True)          # drop empty / stub records
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
df["ntok"] = df.norm.str.count(" ") + 1

audit = {"sources": {}}
for s, g in df.groupby("source"):
    audit["sources"][s] = {"n": len(g), "labels": int(g.label_raw.nunique()), "exact_unique": int(g.h.nunique()),
                           "exact_dup_rate": round(1 - g.h.nunique() / len(g), 4), "median_tokens": int(g.ntok.median())}

# ---- near-duplicates: word TF-IDF cosine over exact-unique docs of the real corpora ----
REAL = ["kaggle", "livecareer", "resumeatlas", "inferenceprince", "synthetic_llm"]
u = df[df.source.isin(REAL)].drop_duplicates(["source", "h"]).reset_index(drop=True)
vec = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True, dtype=np.float32)
X = vec.fit_transform(u.norm)
TH = 0.90
best_sim = np.zeros(len(u), np.float32); best_src = np.empty(len(u), object)
within_near = np.zeros(len(u), bool)
src = u.source.values
for a in range(0, X.shape[0], 2000):
    S = (X[a:a + 2000] @ X.T).toarray()
    for i in range(S.shape[0]):
        S[i, a + i] = 0
    for i in range(S.shape[0]):
        row = S[i]; gi = a + i
        same = src == src[gi]
        within_near[gi] = (row[same] >= TH).any()
        other = ~same
        if other.any():
            j = np.argmax(np.where(other, row, -1)); best_sim[gi] = row[j]; best_src[gi] = src[j]
u["cross_max_sim"] = best_sim; u["cross_best_src"] = best_src; u["within_near_dup"] = within_near

cross = {}
for s, g in u.groupby("source"):
    hits = g[g.cross_max_sim >= TH]
    cross[s] = {"exact_unique_docs": len(g), "near_dup_within_rate": round(g.within_near_dup.mean(), 4),
                "near_dup_with_other_corpus_rate": round(len(hits) / len(g), 4),
                "overlaps_by_corpus": hits.cross_best_src.value_counts().to_dict()}
audit["near_duplicate_threshold"] = TH
audit["cross_corpus"] = cross

# exact cross-corpus overlap matrix
hs = {s: set(g.h) for s, g in df.groupby("source")}
audit["exact_overlap"] = {a: {b: len(hs[a] & hs[b]) for b in hs if b != a} for a in hs}

df.drop(columns=["norm"]).to_parquet(PROC / "all_sources.parquet")
u[["source", "h", "cross_max_sim", "cross_best_src", "within_near_dup"]].to_parquet(PROC / "near_dup_index.parquet")
(RES / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
print(json.dumps(audit, indent=1, default=str))
