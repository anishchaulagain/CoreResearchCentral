"""E19 - uncertainty of the duplicate inflation across fold splits (revision, reviewer point on robustness).
The E4 experiment (fixed hyper-parameters, clean benchmark vs duplicate-laden set) repeated with five different
stratified 5-fold splits. Split seed 42 reproduces E4 exactly (sanity check); seeds 1-4 are new.
Output: tables/E19_repeated_cv_folds.csv (one row per protocol x split x fold x model) and E19_repeated_cv.json
(inflation per split, mean, SD and a t-based 95% CI over the five splits).
Env: NIRNAYA_DATA (corpora), NIRNAYA_OUT (needs tables/clean_benchmark_index.csv). Needs run_full.py beside this file."""
import os, re, json, hashlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

DATA = os.environ.get("NIRNAYA_DATA", "."); OUT = os.environ.get("NIRNAYA_OUT", "./e19_out"); HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{OUT}/tables", exist_ok=True)
SPLIT_SEEDS, FOLDS, NJOBS = [42, 1, 2, 3, 4], 5, int(os.environ.get("E19_JOBS", "3"))
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()
src = open(os.path.join(HERE, "run_full.py"), encoding="utf-8").read()
exec(src[src.index("KAGGLE_MAP = {"):src.index("SYNTH_MAP = {")])

# ---- clean and dirty sets exactly as run_full.py / run_nlp_extras.py build them ----
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
df = pd.concat([pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}),
                pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}),
                pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text})], ignore_index=True)
df["norm"] = df.text.map(norm); df = df[df.norm.str.count(" ") + 1 >= 50].reset_index(drop=True)
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
df["label"] = [KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l for s, l in zip(df.source, df.label_raw)]
idx = pd.read_csv(f"{OUT}/tables/clean_benchmark_index.csv"); FIELDS = sorted(idx.label.unique())
texts = dict(zip(df.h, df.norm))
clean = idx.assign(norm=idx.h.map(texts)); assert clean.norm.notna().all()
dirty = df[df.label.isin(FIELDS)].reset_index(drop=True)
SETS = {"clean": (clean.norm.values, np.array([FIELDS.index(l) for l in clean.label]), clean.h.values),
        "dirty": (dirty.norm.values, np.array([FIELDS.index(l) for l in dirty.label]), dirty.h.values)}
print("clean", len(clean), "dirty", len(dirty), "fields", len(FIELDS), flush=True)

def tfidf(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
MODELS = lambda: [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                  ("kNN (2024: k=5, Euclid)", KNeighborsClassifier(n_neighbors=5)),
                  ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]

def run(prot, seed):
    X, y, h = SETS[prot]; rows = []
    for fi, (trn, tst) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y)):
        v = tfidf(); Xa = v.fit_transform(X[trn]); Xb = v.transform(X[tst]); seen = float(np.isin(h[tst], h[trn]).mean())
        for name, est in MODELS():
            p = est.fit(Xa, y[trn]).predict(Xb)
            rows.append({"protocol": prot, "split_seed": seed, "fold": fi, "model": name, "accuracy": accuracy_score(y[tst], p),
                         "macro_f1": f1_score(y[tst], p, average="macro"), "test_exact_seen_in_train": seen})
    print(prot, "split", seed, "done", flush=True); return rows

out = Parallel(n_jobs=NJOBS)(delayed(run)(p, s) for s in SPLIT_SEEDS for p in ("clean", "dirty"))
R = pd.DataFrame([r for rows in out for r in rows]); R.to_csv(f"{OUT}/tables/E19_repeated_cv_folds.csv", index=False)
per = R.groupby(["model", "split_seed", "protocol"]).macro_f1.mean().unstack("protocol")
per["inflation_pp"] = 100 * (per.dirty - per.clean)
res = {}
for m, g in per.groupby(level="model"):
    d = g.inflation_pp.values; se = d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
    res[m] = {"clean_mean": round(float(g.clean.mean()), 4), "clean_sd_over_splits": round(float(g.clean.std(ddof=1)), 4),
              "dirty_mean": round(float(g.dirty.mean()), 4), "dirty_sd_over_splits": round(float(g.dirty.std(ddof=1)), 4),
              "inflation_per_split": {int(s): round(float(v), 3) for (_, s), v in g.inflation_pp.items()},
              "inflation_mean": round(float(d.mean()), 3), "inflation_sd": round(float(d.std(ddof=1)), 3),
              "inflation_ci95": [round(float(d.mean() - t * se), 3), round(float(d.mean() + t * se), 3)],
              "inflation_min": round(float(d.min()), 3)}
json.dump({"split_seeds": SPLIT_SEEDS, "folds": FOLDS, "clean_records": len(clean), "dirty_records": len(dirty), "models": res},
          open(f"{OUT}/E19_repeated_cv.json", "w"), indent=1)
print(json.dumps(res, indent=1), "\nE19 DONE", flush=True)
