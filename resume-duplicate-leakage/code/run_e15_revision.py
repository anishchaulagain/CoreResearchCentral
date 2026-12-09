"""E15 - experiments for the revision.
E15a  independent near-duplicate detector: MinHash over word 5-gram shingles (Jaccard), compared with the TF-IDF cosine detector;
      residual overlap in the main benchmark folds; re-evaluation after removing the union of both detectors' duplicates.
E15b  cross-corpus transfer with bootstrap 95% confidence intervals on every macro-F1.
Needs (same folder): run_full.py (label maps) and clean_benchmark_index.csv; env NIRNAYA_DATA (corpora), NIRNAYA_OUT (output dir)."""
import os, re, json, hashlib, time
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DATA = os.environ.get("NIRNAYA_DATA", "."); OUT = os.environ.get("NIRNAYA_OUT", "./e15_out"); HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{OUT}/tables", exist_ok=True)
SEED, FOLDS, MIN_PER_CLASS, BOOT = 42, 5, 20, 1000
PRIO = {"livecareer": 0, "kaggle": 1, "resumeatlas": 2}
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()

src = open(os.path.join(HERE, "run_full.py"), encoding="utf-8").read()
exec(src[src.index("KAGGLE_MAP = {"):src.index("def canon(row):")])
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
df = pd.concat([pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}),
                pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}),
                pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text})], ignore_index=True)
df["norm"] = df.text.map(norm); df = df[df.norm.str.count(" ") + 1 >= 50].reset_index(drop=True)
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
df["label"] = [KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l for s, l in zip(df.source, df.label_raw)]
B = df[df.label.notna()].reset_index(drop=True)
idx = pd.read_csv(os.path.join(HERE, "clean_benchmark_index.csv")); FIELDS = sorted(idx.label.unique())
if os.environ.get("E15_SAMPLE"):                       # smoke test on a small sample
    keep = set(idx.groupby("label").head(int(os.environ["E15_SAMPLE"])).h)
    B = B[B.h.isin(keep) | B.h.isin(set(B[B.h.isin(keep)].h))].reset_index(drop=True); idx = idx[idx.h.isin(keep)].reset_index(drop=True)
    MIN_PER_CLASS, BOOT = 5, 50
U = B.drop_duplicates("h").reset_index(drop=True); n = len(U); hid = {h: i for i, h in enumerate(U.h)}; B["u"] = B.h.map(hid)
print("unique benchmark-corpus texts", n, flush=True)

# ---------------- E15a-1  MinHash (word 5-gram shingles, 128 permutations, LSH 32x4) ----------------
t0 = time.time(); P_ = (1 << 31) - 1; NPERM, BANDS = 128, 32; R = NPERM // BANDS
rng = np.random.default_rng(SEED); A_ = rng.integers(1, P_, NPERM, dtype=np.uint64); B_ = rng.integers(0, P_, NPERM, dtype=np.uint64)
SH, SIG = [], np.zeros((n, NPERM), np.uint64)
for i, t in enumerate(U.norm):
    w = t.split(); sh = {hashlib.blake2b(" ".join(w[j:j + 5]).encode(), digest_size=8).digest() for j in range(max(1, len(w) - 4))}
    x = np.unique(np.frombuffer(b"".join(sh), dtype=np.uint64) % np.uint64(P_)); SH.append(x)
    SIG[i] = ((A_[:, None] * x[None, :] + B_[:, None]) % np.uint64(P_)).min(1)
buckets = defaultdict(list)
for i in range(n):
    for b in range(BANDS): buckets[(b, SIG[i, b * R:(b + 1) * R].tobytes())].append(i)
cand = set()
for v in buckets.values():
    if 1 < len(v) <= 400:
        for a in range(len(v)):
            for c in range(a + 1, len(v)): cand.add((v[a], v[c]))
def jacc(a, b):
    inter = np.intersect1d(SH[a], SH[b], assume_unique=True).size
    return inter / (SH[a].size + SH[b].size - inter)
JP = {(a, b): jacc(a, b) for a, b in cand}
print(f"minhash candidates {len(cand):,} ({time.time() - t0:.0f}s)", flush=True)

# ---------------- E15a-2  TF-IDF cosine pairs (same representation as the main audit, computed on these texts) ----------------
vec = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True, dtype=np.float32, max_features=65_536); XU = vec.fit_transform(U.norm).tocsr()
CP = {}
try:
    import torch; assert torch.cuda.is_available()
    D = torch.empty((n, XU.shape[1]), dtype=torch.float16, device="cuda")
    for a in range(0, n, 4096): D[a:a + 4096] = torch.from_numpy(XU[a:a + 4096].toarray()).to("cuda", torch.float16)
    for a in range(0, n, 2048):
        S = D[a:a + 2048] @ D[a:].T; r, c = torch.nonzero(S >= 0.799, as_tuple=True); m = c > r; r, c = r[m], c[m]
        for i, j, s in zip((r + a).tolist(), (c + a).tolist(), S[r, c].float().tolist()): CP[(i, j)] = s
    del D; torch.cuda.empty_cache()
except Exception as e:
    print("CPU cosine fallback:", e, flush=True); XT = XU.T.tocsr()
    for a in range(0, n, 1000):
        S = (XU[a:a + 1000] @ XT[:, a:]).toarray(); r, c = np.nonzero(S >= 0.8); m = c > r
        for i, j, s in zip(r[m] + a, c[m] + a, S[r[m], c[m]]): CP[(int(i), int(j))] = float(s)   # S is block-relative
cosine_of = lambda p: CP.get(p, float((XU[p[0]] @ XU[p[1]].T).toarray()[0, 0]))

# ---------------- agreement between the detectors ----------------
cos90 = {p for p, s in CP.items() if s >= 0.90}
agree = {}
for J in [0.5, 0.7, 0.8]:
    mh = {p for p, s in JP.items() if s >= J}
    agree[f"jaccard>={J}"] = {"minhash_pairs": len(mh), "also_cosine>=0.90": len(mh & cos90),
                              "minhash_only": len(mh - cos90),
                              "share_of_cosine_pairs_found": round(len(mh & cos90) / max(1, len(cos90)), 4)}
cos_j = [JP.get(p, jacc(*p)) for p in list(cos90)[:20000]]
agree["cosine>=0.90_pairs"] = len(cos90); agree["median_jaccard_of_cosine_pairs"] = float(np.median(cos_j)) if cos_j else None
mh_only = [p for p, s in JP.items() if s >= 0.5 and p not in cos90]
agree["median_cosine_of_minhash_only_pairs"] = float(np.median([cosine_of(p) for p in mh_only[:5000]])) if mh_only else None
print(json.dumps(agree, indent=1), flush=True)

# ---------------- residual overlap inside the main benchmark folds ----------------
cl = idx.assign(u=idx.h.map(hid)); y = np.array([FIELDS.index(l) for l in cl.label]); u_of = cl.u.values
partners = defaultdict(set)
for (a, b), s in JP.items():
    if s >= 0.5: partners[a].add(b); partners[b].add(a)
res = []
for fi, (trn, tst) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(cl, y)):
    tr_u = set(u_of[trn]); hit = [bool(partners[u] & tr_u) for u in u_of[tst]]
    res.append(float(np.mean(hit)))
residual = {"share_of_test_resumes_with_jaccard>=0.5_partner_in_training_fold": round(float(np.mean(res)), 4), "per_fold": [round(x, 4) for x in res]}
print(residual, flush=True)

# ---------------- benchmark after removing the union of both detectors' duplicates ----------------
def tfidf(): return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
MODELS = lambda: [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                  ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]
def build(pairs):
    pi = np.array([p[0] for p in pairs], int); pj = np.array([p[1] for p in pairs], int)
    _, comp = connected_components(coo_matrix((np.ones(len(pi)), (pi, pj)), shape=(n, n)), directed=False)
    C = B.assign(cluster=comp[B.u.values], prio=B.source.map(PRIO)); conf = C.groupby("cluster").label.nunique()
    c2 = C[C.cluster.map(conf) == 1].sort_values(["cluster", "prio"]).drop_duplicates("cluster"); c2 = c2[c2.label.isin(FIELDS)]
    cnt = c2.label.value_counts(); return c2[c2.label.map(cnt) >= MIN_PER_CLASS].reset_index(drop=True)
def cv(data, tag):
    fl = sorted(data.label.unique()); yy = np.array([fl.index(l) for l in data.label]); X = data.norm.values; rows = []
    for fi, (trn, tst) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, yy)):
        v = tfidf(); Xa = v.fit_transform(X[trn]); Xb = v.transform(X[tst])
        for name, est in MODELS():
            p = est.fit(Xa, yy[trn]).predict(Xb)
            rows.append({"setting": tag, "model": name, "fold": fi, "n": len(yy), "fields": len(fl), "accuracy": accuracy_score(yy[tst], p), "macro_f1": f1_score(yy[tst], p, average="macro")})
    return rows
union = sorted(cos90 | {p for p, s in JP.items() if s >= 0.5})
rows = cv(build(sorted(cos90)), "TF-IDF cosine >= 0.90") + cv(build(union), "union: cosine >= 0.90 or Jaccard >= 0.5")
UN = pd.DataFrame(rows); UN.to_csv(f"{OUT}/tables/E15_union_dedup_folds.csv", index=False)
UNs = UN.groupby(["setting", "model"]).agg(n=("n", "first"), fields=("fields", "first"), macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std")).round(4)
UNs.to_csv(f"{OUT}/tables/E15_union_dedup.csv"); print(UNs.to_string(), flush=True)

# ---------------- E15b  cross-corpus transfer with bootstrap CIs ----------------
texts = dict(zip(B.h, B.norm)); clean = idx.assign(norm=idx.h.map(texts))
rng = np.random.default_rng(SEED); xrows = []
for a in ["livecareer", "kaggle", "resumeatlas"]:
    for b in ["livecareer", "kaggle", "resumeatlas"]:
        if a == b: continue
        A1, B1 = clean[clean.source == a], clean[clean.source == b]
        shared = sorted(f for f in set(A1.label) & set(B1.label) if (A1.label == f).sum() >= 5 and (B1.label == f).sum() >= 5)
        if len(shared) < 3: continue
        A1, B1 = A1[A1.label.isin(shared)], B1[B1.label.isin(shared)]
        ya, yb = np.array([shared.index(l) for l in A1.label]), np.array([shared.index(l) for l in B1.label])
        v = tfidf(); Xa = v.fit_transform(A1.norm); Xb = v.transform(B1.norm)
        for name, est in [("svm", LinearSVC(C=1)), ("knn", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute"))]:
            p = est.fit(Xa, ya).predict(Xb)
            bs = [f1_score(yb[i], p[i], average="macro") for i in (rng.integers(0, len(yb), len(yb)) for _ in range(BOOT))]
            xrows.append({"train": a, "test": b, "model": name, "fields": len(shared), "n_train": len(ya), "n_test": len(yb),
                          "macro_f1": f1_score(yb, p, average="macro"), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))})
        print(a, "->", b, "done", flush=True)
XC = pd.DataFrame(xrows); XC.round(4).to_csv(f"{OUT}/tables/E15_cross_corpus_ci.csv", index=False); print(XC.round(3).to_string())

json.dump({"detector_agreement": agree, "residual_overlap_main_benchmark": residual,
           "union_benchmark_records": int(UN[UN.setting.str.startswith("union")].n.iloc[0]),
           "cosine_benchmark_records_recomputed": int(UN[UN.setting.str.startswith("TF-IDF")].n.iloc[0])},
          open(f"{OUT}/E15_revision.json", "w"), indent=1, default=float)
print("E15 DONE", flush=True)
