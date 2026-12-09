"""E16 - validation of the near-duplicate detector for the revision.
E16a  stratified sample of ~200 benchmark-corpus pairs across 7 cosine bands (incl. far below tau) for blind manual annotation;
      every pair is also scored by two alternative detectors: character 5-gram cosine (hashed, no fitting) and word 5-gram Jaccard
      (the quantity MinHash estimates).
E16b  transitive chaining in the tau = 0.90 connected components: how often members of one group are NOT similar to each other.
E16c  alternative de-duplication without chaining (greedy: keep a document unless it has a direct tau-edge to a kept document),
      and the lexical models re-evaluated on it with the same 5-fold protocol.
Env: NIRNAYA_DATA (corpora), NIRNAYA_OUT (output dir). Needs run_full.py (label maps) and clean_benchmark_index.csv beside this file."""
import os, re, json, hashlib
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

DATA = os.environ.get("NIRNAYA_DATA", "."); OUT = os.environ.get("NIRNAYA_OUT", "./e16_out"); HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/annotation", exist_ok=True)
SEED, TAU = 42, 0.90; rng = np.random.default_rng(SEED)
def norm(t): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()
src = open(os.path.join(HERE, "run_full.py"), encoding="utf-8").read()
exec(src[src.index("KAGGLE_MAP = {"):src.index("SYNTH_MAP = {")])

# ---- all five corpora, exactly as the E0 audit (>= 50 tokens, unique normalised texts, audit TF-IDF on all five) ----
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
ip = pd.read_parquet(f"{DATA}/inferenceprince.parquet"); az = pd.read_parquet(f"{DATA}/synthetic_llm_azharali.parquet")
df = pd.concat([pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}),
                pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}),
                pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text}),
                pd.DataFrame({"source": "inferenceprince", "label_raw": ip.instruction.str.extract(r"for a (.+) Job")[0], "text": ip.Resume_test}),
                pd.DataFrame({"source": "synthetic_llm", "label_raw": az.Role, "text": az.Resume})], ignore_index=True)
df["norm"] = df.text.astype(str).map(norm); df = df[df.norm.str.count(" ") + 1 >= 50].reset_index(drop=True)
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
U = df.drop_duplicates("h").reset_index(drop=True); n = len(U); print("unique texts", n, flush=True)
X = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, max_features=65536, dtype=np.float32).fit_transform(U.norm)
XT = X.T.tocsr()                                   # CPU sparse products: the GPUs are busy with fine-tuning
def sims(rows): return np.asarray((X[rows] @ XT).todense(), dtype=np.float32)
def sim1(a, b): return float(X[a].multiply(X[b]).sum())
BENCH = U.source.isin(["kaggle", "livecareer", "resumeatlas"]).values
# top-40 neighbours of every benchmark-corpus text (cosine on unit vectors)
nb_i, nb_j, nb_s = [], [], []
bidx = np.flatnonzero(BENCH)
for a in range(0, len(bidx), 2048):
    rows = bidx[a:a + 2048]
    S = sims(rows); S[np.arange(len(rows)), rows] = -1
    j = np.argpartition(-S, 40, axis=1)[:, :40]; v = np.take_along_axis(S, j, axis=1)
    nb_i.append(np.repeat(rows, 40)); nb_j.append(j.ravel()); nb_s.append(v.ravel())
I, J, Sv = np.concatenate(nb_i), np.concatenate(nb_j), np.concatenate(nb_s)
keep = BENCH[J] & (I < J); I, J, Sv = I[keep], J[keep], Sv[keep]
print("candidate benchmark pairs", len(I), flush=True)

# ---- E16a: stratified, blind annotation sample ----
BANDS = [(0.95, 1.01, 30), (0.90, 0.95, 30), (0.85, 0.90, 30), (0.80, 0.85, 30), (0.70, 0.80, 30), (0.50, 0.70, 30), (0.30, 0.50, 20)]
pick = []
for lo, hi, m in BANDS:
    cand = np.flatnonzero((Sv >= lo) & (Sv < hi))
    if len(cand) < m:                                  # very low band: add random pairs scored directly
        extra, tries = [], 0
        while len(extra) < m - len(cand) and tries < 200_000:
            tries += 1
            a, b = rng.choice(bidx, 2, replace=False); s = sim1(a, b)
            if lo <= s < hi: extra.append((min(a, b), max(a, b), s))
        pick += [(I[c], J[c], float(Sv[c]), f"[{lo:.2f},{min(hi, 1):.2f})") for c in cand] + [(a, b, s, f"[{lo:.2f},{min(hi, 1):.2f})") for a, b, s in extra]
    else:
        for c in rng.choice(cand, m, replace=False): pick.append((I[c], J[c], float(Sv[c]), f"[{lo:.2f},{min(hi, 1):.2f})"))
P = pd.DataFrame(pick, columns=["u_a", "u_b", "tfidf_cosine", "band"]).drop_duplicates(["u_a", "u_b"]).sample(frac=1, random_state=SEED).reset_index(drop=True)
P.insert(0, "pair_id", [f"P{i:03d}" for i in range(len(P))])
hv = HashingVectorizer(analyzer="char_wb", ngram_range=(5, 5), n_features=2 ** 20, alternate_sign=False, norm="l2")
def char5(a, b):
    m = hv.transform([U.norm[a], U.norm[b]]); return float((m[0] @ m[1].T).toarray()[0, 0])
def jac5(a, b):
    sh = lambda t: {" ".join(w[i:i + 5]) for w in [t.split()] for i in range(max(1, len(w) - 4))}
    A, B = sh(U.norm[a]), sh(U.norm[b]); return len(A & B) / max(1, len(A | B))
P["char5_cosine"] = [char5(a, b) for a, b in zip(P.u_a, P.u_b)]
P["word5_jaccard"] = [jac5(a, b) for a, b in zip(P.u_a, P.u_b)]
P["source_a"], P["source_b"] = U.source.values[P.u_a], U.source.values[P.u_b]
P["md5_a"], P["md5_b"] = U.h.values[P.u_a], U.h.values[P.u_b]
P.drop(columns=["u_a", "u_b"]).to_csv(f"{OUT}/annotation/E16a_pair_key.csv", index=False)       # scores: NOT for annotators
sheet = pd.DataFrame({"pair_id": P.pair_id, "resume_A": [U.text.values[a] for a in P.u_a], "resume_B": [U.text.values[b] for b in P.u_b],
                      "same_resume (yes/no)": "", "notes": ""})
for who in ("annotator1", "annotator2"): sheet.to_csv(f"{OUT}/annotation/E16a_sheet_{who}.csv", index=False)
print("annotation pairs", len(P), P.band.value_counts().to_dict(), flush=True)

# ---- E16b: transitive chaining in the tau components over the three benchmark corpora ----
e = Sv >= TAU; ii, jj = I[e], J[e]
G = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)); ncomp, comp = connected_components(G, directed=False)
comp_b = pd.Series(comp[bidx]); sizes = comp_b.value_counts(); big = sizes[sizes >= 3].index
rows = []
for c in big:
    mem = bidx[comp_b.values == c]
    S = np.asarray((X[mem] @ X[mem].T).todense(), dtype=np.float32)
    iu = np.triu_indices(len(mem), 1); s = S[iu]
    rows.append({"size": len(mem), "pairs": len(s), "min_cos": float(s.min()), "share_below_tau": float((s < TAU).mean()),
                 "share_below_0.70": float((s < 0.70).mean()), "share_below_0.50": float((s < 0.50).mean())})
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/tables/E16b_chaining_components.csv", index=False)
chain = {"components_size_ge3": int(len(C)), "docs_in_them": int(C["size"].sum()) if len(C) else 0,
         "components_with_a_pair_below_tau": int((C.min_cos < TAU).sum()) if len(C) else 0,
         "components_with_a_pair_below_0.70": int((C.min_cos < 0.70).sum()) if len(C) else 0,
         "pairs_in_them": int(C.pairs.sum()) if len(C) else 0,
         "pair_share_below_tau": float((C.share_below_tau * C.pairs).sum() / C.pairs.sum()) if len(C) else 0.0,
         "largest_component": int(C["size"].max()) if len(C) else 0, "largest_component_min_cos": float(C.sort_values("size").min_cos.iloc[-1]) if len(C) else 0.0}
print("chaining", chain, flush=True)

# ---- E16c: greedy de-duplication without chaining, same label pipeline, then 5-fold lexical models ----
B = U[BENCH].copy(); B["u"] = bidx
B["label"] = [KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l for s, l in zip(B.source, B.label_raw)]
idx = pd.read_csv(os.path.join(HERE, "clean_benchmark_index.csv")); FIELDS = sorted(idx.label.unique())
B = B[B.label.isin(FIELDS)]
PRIO = {"livecareer": 0, "kaggle": 1, "resumeatlas": 2}
B = B.assign(p=B.source.map(PRIO)).sort_values(["p", "u"])
nbrs = {}
for a, b in zip(ii, jj): nbrs.setdefault(a, set()).add(b); nbrs.setdefault(b, set()).add(a)
kept, kept_set = [], set()
for u in B.u:
    if not (nbrs.get(u, set()) & kept_set): kept.append(u); kept_set.add(u)
G2 = B[B.u.isin(kept_set)].copy()
vc = G2.label.value_counts(); G2 = G2[G2.label.isin(vc[vc >= 20].index)].reset_index(drop=True)
y = np.array([sorted(G2.label.unique()).index(l) for l in G2.label])
res = []
for fi, (trn, tst) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(G2, y)):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)
    Xa = v.fit_transform(G2.norm.values[trn]); Xb = v.transform(G2.norm.values[tst])
    for name, est in [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                      ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]:
        p = est.fit(Xa, y[trn]).predict(Xb)
        res.append({"model": name, "fold": fi, "accuracy": accuracy_score(y[tst], p), "macro_f1": f1_score(y[tst], p, average="macro")})
R = pd.DataFrame(res); R.to_csv(f"{OUT}/tables/E16c_greedy_dedup_folds.csv", index=False)
summ = R.groupby("model")[["accuracy", "macro_f1"]].mean().round(4)
json.dump({"chaining": chain, "greedy_benchmark_records": int(len(G2)), "greedy_fields": int(G2.label.nunique()),
           "main_benchmark_records": int(len(idx)), "greedy_scores": summ.to_dict(orient="index"),
           "annotation_pairs": int(len(P)), "annotation_bands": P.band.value_counts().to_dict()},
          open(f"{OUT}/E16_validation.json", "w"), indent=1)
print(summ, "\ngreedy benchmark", len(G2), "records,", G2.label.nunique(), "fields", flush=True)
print("E16 DONE", flush=True)
