"""E18 step 2 - transfer between the de-duplicated benchmark and two independent external corpora.
Only labels with a clear one-to-one benchmark field are mapped; everything else is left out (see the maps below).
For each external corpus: overlap check against the benchmark (exact MD5 and TF-IDF cosine >= 0.90), then
train benchmark -> test external and train external -> test benchmark on the shared fields, plus an in-domain 5-fold reference
on each side restricted to the same fields. Bootstrap 95% CIs (1,000 resamples) on every macro-F1."""
import os, re, json, hashlib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
W = "/kaggle/working/dup_rev"; D = f"{W}/external"; OUT = f"{W}/out_e18"; os.makedirs(OUT, exist_ok=True)
SEED, PER_FIELD, BOOT = 42, 400, 1000; rng = np.random.default_rng(SEED)
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
DJINNI_MAP = {"Java": "Java Developer", "Python": "Python Developer", ".NET": "DotNet Developer", "QA": "Testing", "QA Automation": "Testing",
              "DevOps": "DevOps", "Data Science": "Data Science", "Business Analyst": "Business Analyst", "HR": "Human Resources",
              "Recruiter": "Human Resources", "Sales": "Sales", "SQL": "SQL Developer", "Design": "Designing", "Project Manager": "PMO",
              "Security": "Network Security Engineer"}
JT_MAP = {"Java_Developer": "Java Developer", "Python_Developer": "Python Developer", "Database_Administrator": "Database",
          "Security_Analyst": "Network Security Engineer", "Project_manager": "PMO", "Web_Developer": "Web Designing"}

# ---- benchmark texts (same reconstruction as the other scripts) ----
src = open(f"{W}/run_full.py", encoding="utf-8").read(); exec(src[src.index("KAGGLE_MAP = {"):src.index("SYNTH_MAP = {")])
k = pd.read_csv(f"{W}/data/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{W}/data/livecareer.parquet"); ra = pd.read_parquet(f"{W}/data/resumeatlas.parquet")
texts = {}
for raw in (k.Resume, lc.Resume_str, ra.Text):
    for t in raw.astype(str): n = norm(t); texts[md5(n)] = n
bench = pd.read_csv(f"{W}/clean_benchmark_index.csv"); bench["norm"] = bench.h.map(texts); assert bench.norm.notna().all()

# ---- external corpora with conservative label maps; at most PER_FIELD documents per field (seeded) ----
dj = pd.read_parquet([p for p in __import__("glob").glob(f"{D}/djinni/**/*.parquet", recursive=True)][0])
dj = pd.DataFrame({"label": dj["Primary Keyword"].map(DJINNI_MAP), "norm": dj.CV.astype(str).map(norm)}).dropna()
jt = pd.read_parquet(f"{D}/jt2020.parquet")
jt["fields"] = jt.labels.map(lambda ls: sorted({JT_MAP[l] for l in ls if l in JT_MAP}))
jt = jt[jt.fields.str.len() == 1]; jt = pd.DataFrame({"label": jt.fields.str[0], "norm": jt.text.map(norm)})
def prep(df):
    df = df[df.norm.str.count(" ") + 1 >= 50].copy(); df["h"] = df.norm.map(md5); df = df.drop_duplicates("h")
    return df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), PER_FIELD), random_state=SEED)).reset_index(drop=True)
EXT = {"Djinni": prep(dj), "JT-2020": prep(jt)}

def boot_ci(y, p):
    n = len(y); s = [f1_score(y[i], p[i], average="macro") for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
def models(): return [("Linear SVM", LinearSVC(C=1)), ("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                      ("Multinomial NB", MultinomialNB(alpha=0.03))]
def vec(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
def run(train, test, tag):
    out = []; v = vec(); Xa = v.fit_transform(train.norm); Xb = v.transform(test.norm)
    for name, est in models():
        p = est.fit(Xa, train.label.values).predict(Xb); y = test.label.values; lo, hi = boot_ci(y, p)
        out.append({"setting": tag, "model": name, "n_train": len(train), "n_test": len(test), "fields": train.label.nunique(),
                    "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"), "ci_low": lo, "ci_high": hi})
    return out
def indomain(df, tag):
    y = df.label.values; oof = {n: np.empty(len(df), dtype=object) for n, _ in models()}
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y):
        v = vec(); Xa = v.fit_transform(df.norm.values[trn]); Xb = v.transform(df.norm.values[tst])
        for name, est in models(): oof[name][tst] = est.fit(Xa, y[trn]).predict(Xb)
    res = []
    for name, p in oof.items():
        lo, hi = boot_ci(y, p)
        res.append({"setting": tag, "model": name, "n_train": int(len(df) * 0.8), "n_test": len(df), "fields": df.label.nunique(),
                    "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"), "ci_low": lo, "ci_high": hi})
    return res

rows, overlap = [], {}
for name, ext in EXT.items():
    shared = sorted(set(ext.label) & set(bench.label))
    ext = ext[ext.label.isin(shared)].reset_index(drop=True); b = bench[bench.label.isin(shared)].reset_index(drop=True)
    # overlap with the benchmark: exact hash and near-duplicate (cosine >= 0.90) on a common TF-IDF
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, max_features=65536, dtype=np.float32).fit(pd.concat([b.norm, ext.norm]))
    Xb, Xe = v.transform(b.norm), v.transform(ext.norm)
    near = int(sum(((Xe[i:i + 500] @ Xb.T).max(axis=1).toarray().ravel() >= 0.90).sum() for i in range(0, Xe.shape[0], 500)))
    overlap[name] = {"shared_fields": shared, "external_docs": len(ext), "benchmark_docs": len(b),
                     "exact_overlap": int(ext.h.isin(set(b.h)).sum()), "near_overlap_cos_ge_0.90": near}
    print(name, overlap[name], flush=True)
    rows += run(b, ext, f"benchmark -> {name}") + run(ext, b, f"{name} -> benchmark")
    rows += indomain(b, f"benchmark in-domain ({name} fields)") + indomain(ext, f"{name} in-domain")
R = pd.DataFrame(rows).round(4); R.to_csv(f"{OUT}/E18_external_transfer.csv", index=False)
json.dump({"overlap": overlap, "per_field_cap": PER_FIELD, "djinni_map": DJINNI_MAP, "jt_map": JT_MAP,
           "external_label_counts": {n: e.label.value_counts().to_dict() for n, e in EXT.items()}},
          open(f"{OUT}/E18_external.json", "w"), indent=1, default=int)
print(R.to_string(), "\nE18 DONE", flush=True)
