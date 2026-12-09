"""E10 - label/title leakage ablation on the de-duplicated benchmark produced by run_full.py.
Variants: original text; first 10 tokens removed (job-title header); every token of the field's own name masked.
Same 5-fold splits (seed 42) and fixed hyper-parameters as E4."""
import os, re, json, hashlib, glob
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

DATA = os.environ.get("NIRNAYA_DATA", "/kaggle/working/nirnaya/data")
OUT = os.environ.get("NIRNAYA_OUT", "/kaggle/working/nirnaya_outputs")
SEED, FOLDS = 42, 5
def norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", str(t).lower()); return re.sub(r"\s+", " ", t).strip()

texts = {}
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
for src, raw in [("kaggle", k.Resume), ("livecareer", lc.Resume_str), ("resumeatlas", ra.Text)]:
    for t in raw.astype(str):
        n = norm(t); texts[hashlib.md5(n.encode()).hexdigest()] = n
idx = pd.read_csv(f"{OUT}/tables/clean_benchmark_index.csv")
idx["norm"] = idx.h.map(texts); assert idx.norm.notna().all()
fields = sorted(idx.label.unique()); y = np.array([fields.index(l) for l in idx.label])

def label_words(row):
    w = set(norm(row.label).split()) | set(norm(row.label_raw).split())
    return {x for x in w if len(x) > 1}
def drop_head(t, n=10): return " ".join(t.split()[n:])
def mask_label(t, words): return " ".join("_" if w in words else w for w in t.split())
# mask the words of EVERY field name (not only the true one), otherwise the mask itself would leak the label
all_label_words = set().union(*[label_words(r) for r in idx.itertuples()])
variants = {"original": idx.norm.tolist(),
            "first 10 tokens removed": [drop_head(t) for t in idx.norm],
            "all field-name words masked": [mask_label(t, all_label_words) for t in idx.norm],
            "both": [mask_label(drop_head(t), all_label_words) for t in idx.norm]}
head_has_label = np.mean([bool(set(t.split()[:10]) & label_words(r)) for t, r in zip(idx.norm, idx.itertuples())])

folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(idx, y))
rows = []
for vname, X_text in variants.items():
    X_text = np.array(X_text, dtype=object)
    for fi, (trn, tst) in enumerate(folds):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
        Xa = v.fit_transform(X_text[trn]); Xb = v.transform(X_text[tst])
        for mname, est in [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                           ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]:
            p = est.fit(Xa, y[trn]).predict(Xb)
            rows.append({"variant": vname, "model": mname, "fold": fi, "accuracy": accuracy_score(y[tst], p), "macro_f1": f1_score(y[tst], p, average="macro")})
    print(vname, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/tables/E10_title_leakage_folds.csv", index=False)
S = R.groupby(["model", "variant"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
S.to_csv(f"{OUT}/tables/E10_title_leakage.csv"); print(S)
json.dump({"share_of_resumes_with_field_name_in_first_10_tokens": round(float(head_has_label), 4),
           "masked_vocabulary_size": len(all_label_words)}, open(f"{OUT}/E10_title_leakage.json", "w"), indent=1)
print("head_has_label", head_has_label)
