"""Experiments for the college-journal paper: the 2024 résumé analyser and its re-evaluation.
Uses only the project's own merged dataset (1,432 résumés). It is small, so it runs on a CPU in well under a minute.
Usage: python run_experiments.py <original_merged_1432.csv> <out_dir>"""
import sys, re, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

CSV, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEED, FOLDS = 42, 5

def clean_resume(txt):          # verbatim from the 2024 project notebook
    t = re.sub(r'http\S+\s', ' ', txt); t = re.sub('RT|cc', ' ', t); t = re.sub(r'#\S+\s', ' ', t)
    t = re.sub(r'@\S+', '  ', t)
    t = re.sub('[%s]' % re.escape('''!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~'''), ' ', t)
    t = re.sub(r'[^\x00-\x7f]', ' ', t); return re.sub(r'\s+', ' ', t)
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()

d = pd.read_csv(CSV); d["Resume"] = d.Resume.astype(str).map(clean_resume)
d["h"] = d.Resume.map(lambda s: hashlib.md5(norm(s).encode()).hexdigest())
d["source"] = np.where(d.Category.str.isupper(), "LiveCareer", "Kaggle")     # label casing identifies the source corpus
le = LabelEncoder().fit(d.Category); y = le.transform(d.Category)
vec = lambda: TfidfVectorizer(stop_words="english")                           # the project's representation

def models():
    return {
        "k-NN (original, k=5, Euclidean)": (OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)), None),
        "k-NN (cosine, tuned k)": (KNeighborsClassifier(metric="cosine", algorithm="brute", weights="distance"), {"n_neighbors": [1, 3, 5, 9, 15]}),
        "Multinomial naive Bayes": (MultinomialNB(), {"alpha": [0.01, 0.1, 1.0]}),
        "Logistic regression": (LogisticRegression(max_iter=3000), {"C": [1, 10, 100]}),
        "Linear SVM": (LinearSVC(), {"C": [0.1, 1, 10]}),
    }
def fit_predict(est, grid, Xa, ya, Xb):
    if grid is None: return est.fit(Xa, ya).predict(Xb)
    cv = min(3, int(np.bincount(ya).min())) if np.bincount(ya).min() >= 2 else 2
    return GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(Xa, ya).best_estimator_.predict(Xb)

# ---------------- A. dataset and duplicate statistics ----------------
stats = {"records": len(d), "fields": int(d.Category.nunique()), "unique_texts": int(d.h.nunique()),
         "exact_duplicate_records": int(len(d) - d.h.nunique()),
         "duplicate_rate": round(1 - d.h.nunique() / len(d), 4),
         "largest_copy_count": int(d.h.value_counts().max()),
         "by_source": {s: {"records": int((g := d[d.source == s]).shape[0]), "unique": int(g.h.nunique()), "fields": int(g.Category.nunique()),
                           "duplicate_rate": round(1 - g.h.nunique() / len(g), 4)} for s in ["Kaggle", "LiveCareer"]},
         "label_conflicts": int((d.groupby("h").Category.nunique() > 1).sum())}

# ---------------- B. the original protocol, reproduced ----------------
idx = np.arange(len(d)); tr, te = train_test_split(idx, test_size=0.2, random_state=SEED)
V0 = vec(); X0 = V0.fit_transform(d.Resume)                                   # fitted on ALL data, as in 2024
m0 = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)).fit(X0[tr], y[tr]); p0 = m0.predict(X0[te])
seen = np.isin(d.h.values[te], d.h.values[tr])
repro = {"test_docs": int(len(te)), "train_accuracy": round(accuracy_score(y[tr], m0.predict(X0[tr])), 4),
         "test_accuracy": round(accuracy_score(y[te], p0), 4), "weighted_f1": round(f1_score(y[te], p0, average="weighted"), 4),
         "test_docs_with_copy_in_train": int(seen.sum()), "leak_rate": round(seen.mean(), 4),
         "accuracy_on_copied": round(accuracy_score(y[te][seen], p0[seen]), 4),
         "accuracy_on_unseen": round(accuracy_score(y[te][~seen], p0[~seen]), 4), "unseen_docs": int((~seen).sum())}

# ---------------- C. three protocols x five models ----------------
dd = d.drop_duplicates("h").reset_index(drop=True)
cnt = dd.Category.value_counts(); dd = dd[dd.Category.map(cnt) >= FOLDS].reset_index(drop=True)
le2 = LabelEncoder().fit(dd.Category); y2 = le2.transform(dd.Category)
rows = []
for name, (est, grid) in models().items():
    # P1: original protocol (duplicates kept, vectoriser fitted on all data, random 80/20 split)
    p = fit_predict(est, grid, X0[tr], y[tr], X0[te])
    rows.append({"model": name, "protocol": "P1 original split", "accuracy": accuracy_score(y[te], p), "macro_f1": f1_score(y[te], p, average="macro"),
                 "acc_copied": accuracy_score(y[te][seen], p[seen]), "acc_unseen": accuracy_score(y[te][~seen], p[~seen])})
    # P2: same split, vectoriser fitted on the training part only
    v = vec(); Xa = v.fit_transform(d.Resume.values[tr]); Xb = v.transform(d.Resume.values[te]); p = fit_predict(est, grid, Xa, y[tr], Xb)
    rows.append({"model": name, "protocol": "P2 train-only vectoriser", "accuracy": accuracy_score(y[te], p), "macro_f1": f1_score(y[te], p, average="macro")})
    # P3: de-duplicated, stratified 5-fold CV, vectoriser inside each fold
    accs, f1s, oof = [], [], np.full(len(dd), -1)
    for trn, tst in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dd, y2):
        v = vec(); Xa = v.fit_transform(dd.Resume.values[trn]); Xb = v.transform(dd.Resume.values[tst])
        p = fit_predict(est, grid, Xa, y2[trn], Xb); oof[tst] = p
        accs.append(accuracy_score(y2[tst], p)); f1s.append(f1_score(y2[tst], p, average="macro"))
    rows.append({"model": name, "protocol": "P3 de-duplicated 5-fold CV", "accuracy": np.mean(accs), "accuracy_sd": np.std(accs),
                 "macro_f1": np.mean(f1s), "macro_f1_sd": np.std(f1s)})
    np.save(OUT / f"oof_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.npy", oof)
    print(name, "done", flush=True)
R = pd.DataFrame(rows); R.round(4).to_csv(OUT / "protocol_comparison.csv", index=False)

# ---------------- D. k sweep for the original k-NN under P1 and P3 ----------------
ks, sweep = [1, 2, 3, 5, 7, 9, 15, 25], []
for k in ks:
    p = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=k)).fit(X0[tr], y[tr]).predict(X0[te])
    f3 = []
    for trn, tst in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dd, y2):
        v = vec(); Xa = v.fit_transform(dd.Resume.values[trn]); Xb = v.transform(dd.Resume.values[tst])
        f3.append(accuracy_score(y2[tst], OneVsRestClassifier(KNeighborsClassifier(n_neighbors=k)).fit(Xa, y2[trn]).predict(Xb)))
    sweep.append({"k": k, "P1_accuracy": accuracy_score(y[te], p), "P3_accuracy": np.mean(f3)})
pd.DataFrame(sweep).round(4).to_csv(OUT / "k_sweep.csv", index=False)

# ---------------- E. per-field and per-source analysis of the best P3 model ----------------
p3 = R[R.protocol.str.startswith("P3")].sort_values("macro_f1", ascending=False)
best = p3.model.iloc[0]; oof = np.load(OUT / f"oof_{re.sub(r'[^A-Za-z0-9]+', '_', best)}.npy")
orig = np.load(OUT / f"oof_{re.sub(r'[^A-Za-z0-9]+', '_', 'k-NN (original, k=5, Euclidean)')}.npy")
pf = []
for c, lab in enumerate(le2.classes_):
    m = y2 == c
    pf.append({"field": lab, "source": "LiveCareer" if lab.isupper() else "Kaggle", "support": int(m.sum()),
               "f1_best": f1_score(y2 == c, oof == c), "f1_original_knn": f1_score(y2 == c, orig == c)})
PF = pd.DataFrame(pf); PF.round(4).to_csv(OUT / "per_field_f1.csv", index=False)
src = PF.groupby("source")[["f1_best", "f1_original_knn"]].mean().round(4).to_dict("index")
conf = pd.Series([f"{le2.classes_[a]} -> {le2.classes_[b]}" for a, b in zip(y2, oof) if a != b]).value_counts().head(8).to_dict()

json.dump({"dataset": stats, "reproduction": repro, "dedup_records": len(dd), "dedup_fields": int(dd.Category.nunique()),
           "best_p3_model": best, "per_source_macro_f1": src, "top_confusions_best_model": conf},
          open(OUT / "summary.json", "w"), indent=1, default=float)
print(json.dumps({"dataset": stats, "reproduction": repro}, indent=1, default=float))
print(R.round(4).to_string()); print(pd.DataFrame(sweep).round(4).to_string()); print("best:", best, src)
