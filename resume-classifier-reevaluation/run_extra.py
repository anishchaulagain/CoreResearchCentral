"""Additional experiments for the college-journal paper (all small; CPU, about 2-3 minutes).
 X1  repeated random splits (20 seeds) under the original protocol: leak rate, accuracy on copied / unseen test résumés
 X2  tutorial-style setting: Kaggle subset only, 80/20 split, k-NN -- and the same subset de-duplicated
 X3  feature ablation under de-duplicated 5-fold CV (stop-words, bigrams, sublinear tf)
 X4  statistics on de-duplicated OOF predictions: bootstrap 95% CIs and an exact McNemar test (linear SVM vs original k-NN)
 X5  learning curve under de-duplicated CV
Usage: python run_extra.py <original_merged_1432.csv> <out_dir>"""
import sys, re, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

CSV, OUT = sys.argv[1], Path(sys.argv[2]); SEED, FOLDS = 42, 5
def clean_resume(txt):
    t = re.sub(r'http\S+\s', ' ', txt); t = re.sub('RT|cc', ' ', t); t = re.sub(r'#\S+\s', ' ', t)
    t = re.sub(r'@\S+', '  ', t)
    t = re.sub('[%s]' % re.escape('''!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~'''), ' ', t)
    t = re.sub(r'[^\x00-\x7f]', ' ', t); return re.sub(r'\s+', ' ', t)
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()
d = pd.read_csv(CSV); d["Resume"] = d.Resume.astype(str).map(clean_resume)
d["h"] = d.Resume.map(lambda s: hashlib.md5(norm(s).encode()).hexdigest())
y = LabelEncoder().fit_transform(d.Category)
KNN = lambda: OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)); SVM = lambda: LinearSVC(C=1)
vec = lambda **kw: TfidfVectorizer(stop_words="english", **kw)

# ---------------- X1 repeated random splits ----------------
X0 = vec().fit_transform(d.Resume); rows = []
for s in range(20):
    tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=s); seen = np.isin(d.h.values[te], d.h.values[tr])
    for name, mk in [("k-NN (original)", KNN), ("Linear SVM", SVM)]:
        p = mk().fit(X0[tr], y[tr]).predict(X0[te])
        rows.append({"seed": s, "model": name, "leak_rate": seen.mean(), "accuracy": accuracy_score(y[te], p),
                     "acc_copied": accuracy_score(y[te][seen], p[seen]), "acc_unseen": accuracy_score(y[te][~seen], p[~seen])})
X1 = pd.DataFrame(rows); X1.to_csv(OUT / "x1_seeds.csv", index=False)
X1s = X1.groupby("model")[["leak_rate", "accuracy", "acc_copied", "acc_unseen"]].agg(["mean", "std", "min", "max"]).round(4)

# ---------------- X2 tutorial-style Kaggle-only setting ----------------
k = d[~d.Category.str.isupper()].reset_index(drop=True); yk = LabelEncoder().fit_transform(k.Category)
Xk = vec().fit_transform(k.Resume); tr, te = train_test_split(np.arange(len(k)), test_size=0.2, random_state=SEED)
seen = np.isin(k.h.values[te], k.h.values[tr]); pk = KNN().fit(Xk[tr], yk[tr]).predict(Xk[te])
kd = k.drop_duplicates("h").reset_index(drop=True); ykd = LabelEncoder().fit_transform(kd.Category)
cnt = pd.Series(ykd).value_counts(); keep = pd.Series(ykd).map(cnt).values >= 3
kd, ykd = kd[keep].reset_index(drop=True), LabelEncoder().fit_transform(kd.Category[keep])
accs = []
for trn, tst in StratifiedKFold(3, shuffle=True, random_state=SEED).split(kd, ykd):
    v = vec(); a = v.fit_transform(kd.Resume.values[trn]); b = v.transform(kd.Resume.values[tst])
    accs.append(accuracy_score(ykd[tst], KNN().fit(a, ykd[trn]).predict(b)))
X2 = {"records": len(k), "unique": int(k.h.nunique()), "fields": int(k.Category.nunique()),
      "split_accuracy": accuracy_score(yk[te], pk), "test_docs": int(len(te)), "leak_rate": float(seen.mean()),
      "acc_copied": accuracy_score(yk[te][seen], pk[seen]), "acc_unseen": accuracy_score(yk[te][~seen], pk[~seen]) if (~seen).any() else None,
      "unseen_docs": int((~seen).sum()), "dedup_records": len(kd), "dedup_fields": int(kd.Category.nunique()),
      "dedup_cv3_accuracy": float(np.mean(accs)), "dedup_cv3_sd": float(np.std(accs))}

# ---------------- de-duplicated data (as in run_experiments.py) ----------------
dd = d.drop_duplicates("h").reset_index(drop=True); c = dd.Category.value_counts(); dd = dd[dd.Category.map(c) >= FOLDS].reset_index(drop=True)
y2 = LabelEncoder().fit_transform(dd.Category); FOLD = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dd, y2))
def cv(mk, **vkw):
    oof = np.zeros(len(dd), int)
    for trn, tst in FOLD:
        v = TfidfVectorizer(**vkw); a = v.fit_transform(dd.Resume.values[trn]); b = v.transform(dd.Resume.values[tst]); oof[tst] = mk().fit(a, y2[trn]).predict(b)
    return oof

# ---------------- X3 feature ablation ----------------
VARIANTS = {"project setting (unigrams, stop-words removed)": dict(stop_words="english"),
            "stop-words kept": dict(),
            "+ bigrams": dict(stop_words="english", ngram_range=(1, 2), min_df=2),
            "+ sublinear tf": dict(stop_words="english", sublinear_tf=True),
            "+ bigrams + sublinear tf": dict(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)}
rows, OOF = [], {}
for vn, kw in VARIANTS.items():
    for name, mk in [("k-NN (original)", KNN), ("Linear SVM", SVM)]:
        o = cv(mk, **kw); OOF[(vn, name)] = o
        rows.append({"variant": vn, "model": name, "accuracy": accuracy_score(y2, o), "macro_f1": f1_score(y2, o, average="macro")})
X3 = pd.DataFrame(rows); X3.round(4).to_csv(OUT / "x3_ablation.csv", index=False)

# ---------------- X4 statistics ----------------
base = "project setting (unigrams, stop-words removed)"; a, b = OOF[(base, "Linear SVM")], OOF[(base, "k-NN (original)")]
rng = np.random.default_rng(SEED); ci = {}
for name, o in [("Linear SVM", a), ("k-NN (original)", b)]:
    bs = [f1_score(y2[i], o[i], average="macro") for i in (rng.integers(0, len(o), len(o)) for _ in range(1000))]
    ci[name] = {"macro_f1": f1_score(y2, o, average="macro"), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))}
w, l = int(((a == y2) & (b != y2)).sum()), int(((a != y2) & (b == y2)).sum())
X4 = {"bootstrap_macro_f1": ci, "svm_correct_knn_wrong": w, "svm_wrong_knn_correct": l, "mcnemar_p": float(binomtest(w, w + l, 0.5).pvalue)}

# ---------------- X5 learning curve ----------------
rows = []
for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
    for name, mk in [("k-NN (original)", KNN), ("Linear SVM", SVM)]:
        accs = []
        for trn, tst in FOLD:
            sub = np.random.default_rng(SEED).permutation(trn)[:max(int(frac * len(trn)), 40)]
            v = vec(); A = v.fit_transform(dd.Resume.values[sub]); B = v.transform(dd.Resume.values[tst])
            accs.append(accuracy_score(y2[tst], mk().fit(A, y2[sub]).predict(B)))
        rows.append({"fraction": frac, "n_train": int(frac * len(FOLD[0][0])), "model": name, "accuracy": float(np.mean(accs))})
X5 = pd.DataFrame(rows); X5.round(4).to_csv(OUT / "x5_learning_curve.csv", index=False)

json.dump({"x1_summary": {m: {k2: {s: float(X1s.loc[m, (k2, s)]) for s in ["mean", "std", "min", "max"]} for k2 in ["leak_rate", "accuracy", "acc_copied", "acc_unseen"]} for m in X1s.index},
           "x2_kaggle_only": X2, "x4_stats": X4}, open(OUT / "extra_summary.json", "w"), indent=1, default=float)
print(X1s.to_string()); print(json.dumps(X2, indent=1, default=float)); print(X3.round(4).to_string()); print(json.dumps(X4, indent=1, default=float)); print(X5.round(4).to_string())
