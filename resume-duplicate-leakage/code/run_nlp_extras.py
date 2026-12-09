"""NLP extras, run after run_full.py on the same Kaggle session.
E11  corpus linguistics: vocabulary, lexical diversity, Jensen-Shannon divergence and OOV rate between corpora,
     correlated with the cross-corpus macro-F1 of E5.
E12  representation vs memorisation: sentence-embedding LR and fine-tuned transformers on the duplicate-laden
     ("dirty") protocol vs the de-duplicated protocol (transformers run on both GPUs).
E13  document length: accuracy by length quartile for each representation (OOF predictions of run_full.py)."""
import os, re, json, glob, time, hashlib, pickle, subprocess, math
from collections import Counter
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

DATA = os.environ.get("NIRNAYA_DATA", "/kaggle/working/nirnaya/data")
OUT = os.environ.get("NIRNAYA_OUT", "/kaggle/working/nirnaya_outputs")
SEED, FOLDS = 42, 5
QUICK = os.environ.get("NIRNAYA_QUICK") == "1"          # smoke test: small dirty sample, tiny model, 1 epoch
FT_MODELS = ["prajjwal1/bert-tiny"] if QUICK else os.environ.get("FT_MODELS", "distilroberta-base,bert-base-uncased").split(",")
def norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", str(t).lower()); return re.sub(r"\s+", " ", t).strip()

# ---- rebuild clean + dirty sets exactly as run_full.py did (same filters, same label maps) ----
src_main = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_full.py"), encoding="utf-8").read()
maps = src_main[src_main.index("KAGGLE_MAP = {"):src_main.index("def canon(row):")]
exec(maps)
k = pd.read_csv(f"{DATA}/kaggle_updated_962.csv"); lc = pd.read_parquet(f"{DATA}/livecareer.parquet"); ra = pd.read_parquet(f"{DATA}/resumeatlas.parquet")
df = pd.concat([pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}),
                pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}),
                pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text})], ignore_index=True)
df["norm"] = df.text.map(norm); df = df[df.norm.str.count(" ") + 1 >= 50].reset_index(drop=True)
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
df["label"] = [KAGGLE_MAP.get(l) if s == "kaggle" else LIVECAREER_MAP.get(l) if s == "livecareer" else l for s, l in zip(df.source, df.label_raw)]
idx = pd.read_csv(f"{OUT}/tables/clean_benchmark_index.csv")
FIELDS = sorted(idx.label.unique())
texts = dict(zip(df.h, df.norm))
clean = idx.assign(norm=idx.h.map(texts)); assert clean.norm.notna().all()
clean["y"] = [FIELDS.index(l) for l in clean.label]
dirty = df[df.label.isin(FIELDS)].reset_index(drop=True); dirty["y"] = [FIELDS.index(l) for l in dirty.label]
if QUICK: dirty = dirty.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 40), random_state=SEED)).reset_index(drop=True)
y_clean = np.load(f"{OUT}/oof/y_true.npy"); assert (y_clean == clean.y.values).all(), "clean order mismatch"
print("clean", len(clean), "dirty", len(dirty), "fields", len(FIELDS), flush=True)

# ======================= E11 corpus linguistics =======================
tok = lambda s: s.split()
res = {}
cnt = {s: Counter(w for t in g.norm for w in tok(t)) for s, g in clean.groupby("source")}
for s, g in clean.groupby("source"):
    toks = [w for t in g.norm for w in tok(t)]
    sample = toks[:200_000]                                   # equal-length sample for type-token ratio
    win = 1000; mattr = np.mean([len(set(sample[i:i + win])) / win for i in range(0, max(1, len(sample) - win), win)])
    res[s] = {"documents": len(g), "tokens": len(toks), "mean_tokens_per_doc": round(len(toks) / len(g), 1),
              "vocabulary": len(cnt[s]), "MATTR_1000": round(float(mattr), 4),
              "docs_with_own_field_name": round(float(np.mean([any(w in set(tok(t)) for w in norm(l).split() if len(w) > 2) for t, l in zip(g.norm, g.label)])), 4)}
pair = []
e5 = pd.read_csv(f"{OUT}/tables/E5_cross_corpus.csv")
for a in cnt:
    for b in cnt:
        if a == b: continue
        shared = sorted(set(clean[clean.source == a].label) & set(clean[clean.source == b].label))
        A = Counter(w for t in clean[(clean.source == a) & clean.label.isin(shared)].norm for w in tok(t))
        B = Counter(w for t in clean[(clean.source == b) & clean.label.isin(shared)].norm for w in tok(t))
        V = sorted(set(A) | set(B)); pa = np.array([A[w] for w in V], float); pb = np.array([B[w] for w in V], float)
        jsd = float(jensenshannon(pa / pa.sum(), pb / pb.sum(), base=2) ** 2)
        btoks = sum(B.values()); oov = sum(c for w, c in B.items() if w not in A) / btoks
        row = {"train": a, "test": b, "shared_fields": len(shared), "JSD_unigram": round(jsd, 4), "OOV_token_rate_test_vs_train": round(oov, 4)}
        for m in e5.model.unique():
            r = e5[(e5.train == a) & (e5.test == b) & (e5.model == m)]
            if len(r): row[f"macro_f1_{m}"] = round(float(r.macro_f1.iloc[0]), 4)
        pair.append(row)
P = pd.DataFrame(pair); P.to_csv(f"{OUT}/tables/E11_corpus_divergence.csv", index=False)
corr = {}
for c in [c for c in P.columns if c.startswith("macro_f1_")]:
    ok = P[c].notna()
    if ok.sum() >= 3:
        corr[c] = {"spearman_vs_JSD": spearmanr(P.JSD_unigram[ok], P[c][ok]).correlation,
                   "spearman_vs_OOV": spearmanr(P.OOV_token_rate_test_vs_train[ok], P[c][ok]).correlation, "n_pairs": int(ok.sum())}
json.dump({"per_corpus": res, "correlations": corr}, open(f"{OUT}/E11_corpus_linguistics.json", "w"), indent=1, default=float)
print(pd.DataFrame(res).T, "\n", P, "\n", corr, flush=True)

# ======================= E13 document length =======================
lens = clean.norm.str.count(" ").values + 1
q = pd.qcut(lens, 4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
rows = []
for fn in glob.glob(f"{OUT}/oof/*.npy"):
    name = os.path.basename(fn)[:-4]
    if name == "y_true": continue
    p = np.load(fn)
    if (p < 0).any(): continue
    for b in q.categories:
        m = np.asarray(q == b)
        rows.append({"model": name, "length_quartile": b, "median_tokens": int(np.median(lens[m])),
                     "accuracy": accuracy_score(y_clean[m], p[m]), "macro_f1": f1_score(y_clean[m], p[m], average="macro")})
for fn in glob.glob(f"{OUT}/finetune/*__fold*.npz"):
    pass
ft = {}
for fn in glob.glob(f"{OUT}/finetune/*__fold*.npz"):
    tag = re.match(r"(.+)__fold\d+\.npz", os.path.basename(fn)).group(1); z = np.load(fn)
    ft.setdefault(tag, np.full(len(clean), -1)); ft[tag][z["tst"]] = z["logits"].argmax(1)
for tag, p in ft.items():
    if (p < 0).any(): continue
    for b in q.categories:
        m = np.asarray(q == b)
        rows.append({"model": tag + " (fine-tuned)", "length_quartile": b, "median_tokens": int(np.median(lens[m])),
                     "accuracy": accuracy_score(y_clean[m], p[m]), "macro_f1": f1_score(y_clean[m], p[m], average="macro")})
L = pd.DataFrame(rows); L.round(4).to_csv(f"{OUT}/tables/E13_length_quartiles.csv", index=False)
print(L.pivot_table(index="model", columns="length_quartile", values="accuracy").round(3), flush=True)

# ======================= E12 dirty vs clean for embeddings and transformers =======================
dfolds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dirty, dirty.y))
rows = []
try:
    from sentence_transformers import SentenceTransformer
    import torch
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu")
    def embed(texts, words=200, max_chunks=8):
        ch, own = [], []
        for i, t in enumerate(texts):
            w = t.split()
            for c in range(0, min(len(w), words * max_chunks), words): ch.append(" ".join(w[c:c + words])); own.append(i)
        E = st.encode(ch, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        out = np.zeros((len(texts), E.shape[1]), np.float32); np.add.at(out, np.array(own), E)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
    Ed = embed(dirty.norm.tolist())
    for fi, (trn, tst) in enumerate(dfolds):
        p = LogisticRegression(C=10, max_iter=3000).fit(Ed[trn], dirty.y.values[trn]).predict(Ed[tst])
        rows.append({"model": "all-MiniLM-L6-v2 + LR", "protocol": "dirty", "fold": fi, "accuracy": accuracy_score(dirty.y.values[tst], p),
                     "macro_f1": f1_score(dirty.y.values[tst], p, average="macro")})
    print("embedding dirty protocol done", flush=True)
except Exception as e:
    print("embedding part skipped:", e, flush=True)

FT_DIR = f"{OUT}/finetune_dirty"; os.makedirs(FT_DIR, exist_ok=True)
worker = f"{OUT}/finetune/ft_worker.py"
cfg = {"maxlen": 256, "seed": SEED, "lr": 3e-5, "epochs": 2, "bs": 16}   # identical to the clean-protocol fine-tuning
if QUICK: cfg.update(maxlen=128, epochs=1)
pickle.dump({"texts": dirty.norm.tolist(), "y": dirty.y.tolist(), "folds": [(a.tolist(), b.tolist()) for a, b in dfolds], "cfg": cfg}, open(f"{FT_DIR}/shared.pkl", "wb"))
jobs = [(m, fi) for fi in range(FOLDS) for m in (FT_MODELS if fi % 2 == 0 else FT_MODELS[::-1])]
import torch
ngpu = torch.cuda.device_count(); procs = []
for g in range(ngpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false")
    procs.append(subprocess.Popen(["python", "-u", worker, f"{FT_DIR}/shared.pkl", json.dumps(jobs[g::ngpu]), FT_DIR],
                                  stdout=open(f"{FT_DIR}/worker_gpu{g}.log", "w"), stderr=subprocess.STDOUT, env=env))
while any(p.poll() is None for p in procs): time.sleep(30)
for fn in glob.glob(f"{FT_DIR}/*__fold*.npz"):
    tag, fi = re.match(r"(.+)__fold(\d+)\.npz", os.path.basename(fn)).groups(); z = np.load(fn); tst = z["tst"]; p = z["logits"].argmax(1)
    rows.append({"model": tag + " (fine-tuned)", "protocol": "dirty", "fold": int(fi), "accuracy": accuracy_score(dirty.y.values[tst], p),
                 "macro_f1": f1_score(dirty.y.values[tst], p, average="macro")})
D = pd.DataFrame(rows)
clean_e3 = pd.read_csv(f"{OUT}/tables/E3_benchmark_folds.csv")
clean_e3 = clean_e3[clean_e3.model.isin(set(D.model))].assign(protocol="clean")[["model", "protocol", "fold", "accuracy", "macro_f1"]]
E12 = pd.concat([D, clean_e3]); E12.to_csv(f"{OUT}/tables/E12_representation_inflation_folds.csv", index=False)
S = E12.groupby(["model", "protocol"])[["accuracy", "macro_f1"]].mean().unstack("protocol")
S.columns = [f"{p}_{m}" for m, p in S.columns]
S["inflation_accuracy_pp"] = 100 * (S.dirty_accuracy - S.clean_accuracy); S["inflation_macro_f1_pp"] = 100 * (S.dirty_macro_f1 - S.clean_macro_f1)
S.round(4).to_csv(f"{OUT}/tables/E12_representation_inflation.csv"); print(S.round(4), flush=True)
print("NLP EXTRAS DONE", flush=True)
