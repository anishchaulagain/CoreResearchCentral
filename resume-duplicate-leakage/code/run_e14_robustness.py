"""E14 - robustness checks requested by likely reviewers. Run after run_full.py (needs its outputs).
E14a  same-size control: the duplicate-laden set subsampled to the size of the clean set, so inflation cannot be
      explained by "more training data".
E14b  threshold sensitivity: rebuild the benchmark with near-duplicate thresholds 0.80/0.85/0.90/0.95 (+ exact only)
      and re-evaluate fixed lexical models.
E14c  pair samples for a manual precision check of the near-duplicate detector (per similarity band)."""
import os, re, json, hashlib, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DATA = os.environ.get("NIRNAYA_DATA", "/kaggle/working/nirnaya/data")
OUT = os.environ.get("NIRNAYA_OUT", "/kaggle/working/nirnaya_outputs")
HERE = os.path.dirname(os.path.abspath(__file__))
SEED, FOLDS, MIN_PER_CLASS = 42, 5, 20
PRIO = {"livecareer": 0, "kaggle": 1, "resumeatlas": 2}
def norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", str(t).lower()); return re.sub(r"\s+", " ", t).strip()

src_main = open(os.path.join(HERE, "run_full.py"), encoding="utf-8").read()
exec(src_main[src_main.index("KAGGLE_MAP = {"):src_main.index("def canon(row):")])
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
df = pd.concat([pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}),
                pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}),
                pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text})], ignore_index=True)
df["norm"] = df.text.map(norm); df = df[df.norm.str.count(" ") + 1 >= 50].reset_index(drop=True)
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
df["label"] = [KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l for s, l in zip(df.source, df.label_raw)]
B = df[df.label.notna()].reset_index(drop=True)
idx = pd.read_csv(f"{OUT}/tables/clean_benchmark_index.csv"); FIELDS = sorted(idx.label.unique())
print("benchmark-corpus records", len(B), flush=True)

def tfidf(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
MODELS = lambda: [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                  ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]
def cv(texts, labels, tag, extra):
    fl = sorted(set(labels)); y = np.array([fl.index(l) for l in labels]); texts = np.asarray(texts, dtype=object); rows = []
    for fi, (trn, tst) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, y)):
        v = tfidf(); Xa = v.fit_transform(texts[trn]); Xb = v.transform(texts[tst])
        for name, est in MODELS():
            p = est.fit(Xa, y[trn]).predict(Xb)
            rows.append({"setting": tag, "model": name, "fold": fi, "n": len(y), "fields": len(fl),
                         "accuracy": accuracy_score(y[tst], p), "macro_f1": f1_score(y[tst], p, average="macro"), **extra})
    return rows

# ---------- pairwise similarities among unique benchmark-corpus texts (same representation as E0) ----------
U = B.drop_duplicates("h").reset_index(drop=True); n = len(U)
vec = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True, dtype=np.float32, max_features=65_536)
XU = vec.fit_transform(U.norm).tocsr(); t0 = time.time(); PI, PJ, PS = [], [], []; LOW = 0.80
try:
    import torch; assert torch.cuda.is_available()
    D = torch.empty((n, XU.shape[1]), dtype=torch.float16, device="cuda")
    for a in range(0, n, 4096): D[a:a + 4096] = torch.from_numpy(XU[a:a + 4096].toarray()).to("cuda", torch.float16)
    for a in range(0, n, 2048):
        S = D[a:a + 2048] @ D[a:].T; r, c = torch.nonzero(S >= LOW - 1e-3, as_tuple=True); m = c > r; r, c = r[m], c[m]
        PS.append(S[r, c].float().cpu().numpy()); PI.append((r + a).cpu().numpy()); PJ.append((c + a).cpu().numpy())
    del D; torch.cuda.empty_cache()
except Exception as e:
    print("GPU unavailable, CPU fallback:", e, flush=True); XT = XU.T.tocsr()
    for a in range(0, n, 1000):
        S = (XU[a:a + 1000] @ XT[:, a:]).toarray(); r, c = np.nonzero(S >= LOW); m = c > r
        PS.append(S[r[m], c[m]]); PI.append(r[m] + a); PJ.append(c[m] + a)
pi, pj, ps = np.concatenate(PI), np.concatenate(PJ), np.concatenate(PS)
print(f"pairs >= {LOW}: {len(ps):,} ({time.time() - t0:.0f}s)", flush=True)
hid = {h: i for i, h in enumerate(U.h)}; B["u"] = B.h.map(hid)

# ---------- E14c: pair samples for manual precision check ----------
rng = np.random.default_rng(SEED); samp = []
for lo, hi in [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]:
    sel = np.nonzero((ps >= lo) & (ps < hi))[0]
    for q in rng.choice(sel, size=min(25, len(sel)), replace=False) if len(sel) else []:
        a, b = U.norm[pi[q]], U.norm[pj[q]]
        samp.append({"band": f"[{lo:.2f},{min(hi, 1):.2f})", "cosine": round(float(ps[q]), 4), "text_a": a[:600], "text_b": b[:600],
                     "is_near_duplicate (fill: yes/no)": ""})
pd.DataFrame(samp).to_csv(f"{OUT}/tables/E14c_pair_samples_for_manual_check.csv", index=False)
bands = {f"{lo:.2f}-{hi:.2f}": int(((ps >= lo) & (ps < hi)).sum()) for lo, hi in [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.01)]}

# ---------- E14b: threshold sensitivity ----------
rows, bstats = [], []
for tau in [None, 0.80, 0.85, 0.90, 0.95]:
    m = np.zeros(len(ps), bool) if tau is None else ps >= tau
    _, comp = connected_components(coo_matrix((np.ones(m.sum()), (pi[m], pj[m])), shape=(n, n)), directed=False)
    C = B.assign(cluster=comp[B.u.values], prio=B.source.map(PRIO))
    conf = C.groupby("cluster").label.nunique()
    cl = C[C.cluster.map(conf) == 1].sort_values(["cluster", "prio"]).drop_duplicates("cluster")
    cl = cl[cl.label.isin(FIELDS)]; cnt = cl.label.value_counts(); cl = cl[cl.label.map(cnt) >= MIN_PER_CLASS]
    tag = "exact only" if tau is None else f"tau={tau:.2f}"
    bstats.append({"setting": tag, "records": len(cl), "fields": cl.label.nunique(), "conflict_clusters_dropped": int((conf > 1).sum())})
    rows += cv(cl.norm.values, cl.label.tolist(), tag, {"experiment": "E14b"}); print(tag, len(cl), "done", flush=True)

# ---------- E14a: same-size control ----------
dirty = B[B.label.isin(FIELDS)].reset_index(drop=True)
n_clean = len(idx); frac = n_clean / len(dirty)
sub = dirty.groupby("label", group_keys=False).apply(lambda g: g.sample(max(MIN_PER_CLASS, int(round(len(g) * frac))), random_state=SEED))
sub = sub.sample(frac=1, random_state=SEED).reset_index(drop=True)
rows += cv(sub.norm.values, sub.label.tolist(), "dirty, size-matched", {"experiment": "E14a"})
rows += cv(dirty.norm.values, dirty.label.tolist(), "dirty, full", {"experiment": "E14a"})
print("same-size control done", len(sub), "vs clean", n_clean, flush=True)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/tables/E14_robustness_folds.csv", index=False)
S = R.groupby(["experiment", "setting", "model"]).agg(n=("n", "first"), fields=("fields", "first"),
                                                      accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).round(4)
S.to_csv(f"{OUT}/tables/E14_robustness.csv"); print(S.to_string())
json.dump({"pair_counts_by_band": bands, "benchmark_by_threshold": bstats, "size_matched_dirty_records": len(sub), "clean_records": n_clean},
          open(f"{OUT}/E14_robustness.json", "w"), indent=1)
print("E14 DONE", flush=True)
