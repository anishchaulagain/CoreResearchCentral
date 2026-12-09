"""Generates nirnaya_research.ipynb (Kaggle notebook). Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# NIRNAYA — duplicate-aware, cross-corpus résumé occupation classification

Full experimental pipeline for the NIRNAYA paper. It runs in a single **Run All** and writes everything to `/kaggle/working/nirnaya_outputs/` (results, figures and the deployable model), which is zipped at the end.

**Before running**
1. **Add data** → upload the folder `upload_this_as_kaggle_dataset/` as a private Kaggle dataset (e.g. `nirnaya-resume-data`) and attach it to this notebook.
2. **Settings** → *Accelerator:* **GPU T4 x2** (or P100) · *Internet:* **On** (downloads the sentence-embedding and transformer weights).
3. **Run All.** The full run takes about 1.5–2.5 h on a T4. To check that everything works first, set `QUICK = True` (about 5 min).

| Step | What it produces |
|---|---|
| E0 Audit | exact/near-duplicate rates per corpus, cross-corpus overlap matrix |
| E1 Reproduction | re-runs the original 2024 pipeline (expects **85.02 %**) and measures its train→test duplicate leakage |
| E2 *k*-sweep | *k*, distance metric and vote weighting for *k*-NN under 5-fold CV |
| E3 Benchmark | *k*-NN, Naïve Bayes, logistic regression, linear SVM, frozen sentence embeddings (+LR / +*k*-NN), fine-tuned DistilRoBERTa; 5-fold stratified CV on the de-duplicated benchmark |
| E4 Inflation | each sparse model on the raw (duplicate-laden) data vs. the clean data |
| E5 Cross-corpus | train on one corpus, test on another (shared fields only) |
| E6 Synthetic OOD | real-trained models tested on LLM-generated résumés |
| E7 Statistics | bootstrap 95 % CIs and McNemar tests against the *k*-NN baseline |
| E8 Analysis | per-class F1, confusion pairs, learning curves, explanations |
| E9 Export | calibrated TF-IDF + linear-SVM model for the web app |
""")

code(r"""
import os, re, glob, json, time, hashlib, random, math, warnings, zipfile
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix,
                             classification_report)
import joblib
warnings.filterwarnings("ignore")

# ---------------- settings ----------------
QUICK          = False          # True = small smoke test (~5 min)
SEED           = 42
FOLDS          = 5
NEAR_DUP_TH    = 0.90           # cosine on word TF-IDF; >= this = near-duplicate
MIN_PER_CLASS  = 20             # fields with fewer unique résumés are dropped from the benchmark
BENCH_SOURCES  = ["livecareer", "kaggle", "resumeatlas"]   # real, documented corpora (priority order for duplicates)
RUN_EMBED      = True
EMB_MODELS     = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
RUN_FINETUNE   = True
FT_MODELS      = ["distilroberta-base", "bert-base-uncased"]   # fine-tuned in background workers, one per GPU
FT_EPOCHS, FT_LR, FT_BS, FT_MAXLEN = 2, 3e-5, 16, 256   # sized to fit a Kaggle T4 session budget
FT_FOLDS       = None           # None = all folds; 1 = first fold only
if QUICK:
    FOLDS, FT_FOLDS, FT_EPOCHS = 3, 1, 1
    EMB_MODELS = EMB_MODELS[:1]

OUT = os.environ.get("NIRNAYA_OUT") or ("/kaggle/working/nirnaya_outputs" if os.path.isdir("/kaggle") else os.path.abspath("nirnaya_outputs"))
for d in ["", "figures", "tables", "model", "oof"]:
    os.makedirs(os.path.join(OUT, d), exist_ok=True)
random.seed(SEED); np.random.seed(SEED)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
def savefig(name):
    plt.savefig(f"{OUT}/figures/{name}.png"); plt.savefig(f"{OUT}/figures/{name}.pdf"); plt.close()
def save_json(obj, name):
    with open(f"{OUT}/{name}.json", "w") as f: json.dump(obj, f, indent=1, default=str)
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch, DEVICE = None, "cpu"
print("device:", DEVICE, "| QUICK:", QUICK, "| outputs ->", OUT)
""")

md("## Load the corpora")
code(r"""
def find(name):
    roots = ["/kaggle/input", os.environ.get("NIRNAYA_DATA", "."), "."]
    for r in roots:
        hits = glob.glob(f"{r}/**/{name}", recursive=True)
        if hits: return hits[0]
    raise FileNotFoundError(f"{name} not found — did you attach the nirnaya dataset?")

frames = []
k = pd.read_csv(find("kaggle_updated_962.csv"))
frames.append(pd.DataFrame({"source": "kaggle", "label_raw": k.Category, "text": k.Resume}))
lc = pd.read_parquet(find("livecareer.parquet"))
frames.append(pd.DataFrame({"source": "livecareer", "label_raw": lc.Category, "text": lc.Resume_str}))
ra = pd.read_parquet(find("resumeatlas.parquet"))
frames.append(pd.DataFrame({"source": "resumeatlas", "label_raw": ra.Category, "text": ra.Text}))
ip = pd.read_parquet(find("inferenceprince.parquet"))
frames.append(pd.DataFrame({"source": "inferenceprince", "label_raw": ip.instruction.str.extract(r"for a (.+) Job")[0], "text": ip.Resume_test}))
az = pd.read_parquet(find("synthetic_llm_azharali.parquet"))
frames.append(pd.DataFrame({"source": "synthetic_llm", "label_raw": az.Role, "text": az.Resume}))
try:
    orig = pd.read_csv(find("original_merged_1432.csv"))     # the 2024 NIRNAYA training set (not public)
except FileNotFoundError:
    orig = rep = None; print("original_merged_1432.csv not found: E1 (2024 reproduction, not used in the paper) is skipped")

df = pd.concat(frames, ignore_index=True)
df["text"] = df.text.astype(str)
def norm(t):
    t = re.sub(r"[^a-z0-9]+", " ", str(t).lower())
    return re.sub(r"\s+", " ", t).strip()
df["norm"] = df.text.map(norm)
df["ntok"] = df.norm.str.count(" ") + 1
df = df[df.ntok >= 50].reset_index(drop=True)            # drop empty / stub records
df["h"] = df.norm.map(lambda s: hashlib.md5(s.encode()).hexdigest())
if QUICK:
    df = df.groupby("source", group_keys=False).apply(lambda g: g.sample(min(len(g), 700), random_state=SEED)).reset_index(drop=True)
print(df.groupby("source").agg(n=("h", "size"), labels=("label_raw", "nunique"), median_tokens=("ntok", "median")))
""")

md("## E0 — Corpus audit: exact and near-duplicates, cross-corpus overlap")
code(r"""
# unique texts across all corpora (hash level)
U = df.drop_duplicates("h")[["h", "norm"]].reset_index(drop=True)
hidx = {h: i for i, h in enumerate(U.h)}
h_sources = df.groupby("h").source.agg(lambda s: set(s)).to_dict()
print("globally unique texts:", len(U))

# vocabulary capped at 2^16 terms (rows re-normalised after the cap); cosine computed exactly in fp16 on the GPU
vec = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True, dtype=np.float32, max_features=65_536)
XU = vec.fit_transform(U.norm).tocsr(); n = XU.shape[0]
t0 = time.time(); PI, PJ, PS = [], [], []
if DEVICE == "cuda":
    D = torch.empty((n, XU.shape[1]), dtype=torch.float16, device="cuda")
    for a in range(0, n, 4096): D[a:a + 4096] = torch.from_numpy(XU[a:a + 4096].toarray()).to("cuda", torch.float16)
    CH = 2048
    for a in range(0, n, CH):
        S = D[a:a + CH] @ D[a:].T                               # upper triangle only
        r, c = torch.nonzero(S >= NEAR_DUP_TH - 1e-3, as_tuple=True)
        k = c > r; r, c = r[k], c[k]
        PS.append(S[r, c].float().cpu().numpy()); PI.append((r + a).cpu().numpy()); PJ.append((c + a).cpu().numpy())
    del D, S; torch.cuda.empty_cache()
else:
    XT = XU.T.tocsr(); CH = 1000
    for a in range(0, n, CH):
        S = (XU[a:a + CH] @ XT[:, a:]).toarray()
        r, c = np.nonzero(S >= NEAR_DUP_TH); k = c > r
        PS.append(S[r[k], c[k]]); PI.append(r[k] + a); PJ.append(c[k] + a)
pairs = np.zeros(sum(map(len, PI)), dtype=[("i", "i4"), ("j", "i4"), ("s", "f4")])
if len(pairs): pairs["i"], pairs["j"], pairs["s"] = np.concatenate(PI), np.concatenate(PJ), np.concatenate(PS)
print(f"near-duplicate pairs: {len(pairs):,}  ({time.time()-t0:.0f}s)")

# per-hash: which corpora contain an exact or near-duplicate of it (bit masks, vectorised)
Uh = U.h.values; ALL_SRC = sorted(df.source.unique()); bit = {s: 1 << i for i, s in enumerate(ALL_SRC)}
own = np.array([sum(bit[s] for s in h_sources[h]) for h in Uh], dtype=np.int64)
nm = np.zeros(n, dtype=np.int64)
np.bitwise_or.at(nm, pairs["i"], own[pairs["j"]]); np.bitwise_or.at(nm, pairs["j"], own[pairs["i"]])
near_src = defaultdict(set)
for u in np.nonzero(nm)[0]: near_src[Uh[u]] = {s for s in ALL_SRC if nm[u] & bit[s]}

SRC = ["kaggle", "livecareer", "resumeatlas", "inferenceprince", "synthetic_llm"]
audit, overlap = {}, pd.DataFrame(0.0, index=SRC, columns=SRC)
for s in SRC:
    g = df[df.source == s]; hs = g.h.unique()
    within_near = np.mean([s in near_src[h] for h in hs])
    audit[s] = {"records": len(g), "fields": int(g.label_raw.nunique()), "exact_unique": len(hs),
                "exact_dup_rate": round(1 - len(hs) / len(g), 4), "near_dup_within_rate": round(float(within_near), 4),
                "median_tokens": int(g.ntok.median())}
    for t in SRC:
        if t != s:
            overlap.loc[s, t] = np.mean([(t in h_sources[h]) or (t in near_src[h]) for h in hs])
save_json({"threshold": NEAR_DUP_TH, "per_corpus": audit, "overlap_fraction": overlap.round(4).to_dict()}, "E0_audit")
overlap.to_csv(f"{OUT}/tables/E0_overlap.csv")
print(pd.DataFrame(audit).T); print(overlap.round(3))

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.1]})
A = pd.DataFrame(audit).T.loc[SRC]
ax[0].bar(range(len(SRC)), A.exact_dup_rate * 100, color="#2a5d9f", label="exact")
ax[0].bar(range(len(SRC)), (A.near_dup_within_rate) * 100, color="none", edgecolor="#d9822b", lw=1.2, label="near (≥%.2f)" % NEAR_DUP_TH)
ax[0].set_xticks(range(len(SRC))); ax[0].set_xticklabels(SRC, rotation=30, ha="right"); ax[0].set_ylabel("% of records"); ax[0].legend(frameon=False)
ax[0].set_title("Within-corpus duplication")
im = ax[1].imshow(overlap.values * 100, cmap="Blues", vmin=0, vmax=100)
for i in range(len(SRC)):
    for j in range(len(SRC)):
        if i != j: ax[1].text(j, i, f"{overlap.values[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                              color="white" if overlap.values[i, j] > .5 else "black")
ax[1].set_xticks(range(len(SRC))); ax[1].set_xticklabels(SRC, rotation=30, ha="right"); ax[1].set_yticks(range(len(SRC))); ax[1].set_yticklabels(SRC)
ax[1].set_title("% of row corpus duplicated in column corpus"); plt.colorbar(im, ax=ax[1], fraction=0.046)
savefig("E0_audit")
""")

md("## Harmonised taxonomy and the de-duplicated benchmark")
code(r"""
KAGGLE_MAP = {"Data Science": "Data Science", "HR": "Human Resources", "Advocate": "Advocate", "Arts": "Arts",
  "Web Designing": "Web Designing", "Mechanical Engineer": "Mechanical Engineer", "Sales": "Sales",
  "Health and fitness": "Health and Fitness", "Civil Engineer": "Civil Engineer", "Java Developer": "Java Developer",
  "Business Analyst": "Business Analyst", "SAP Developer": "SAP Developer", "Automation Testing": "Testing",
  "Electrical Engineering": "Electrical Engineering", "Operations Manager": "Operations Manager",
  "Python Developer": "Python Developer", "DevOps Engineer": "DevOps", "Network Security Engineer": "Network Security Engineer",
  "PMO": "PMO", "Database": "Database", "Hadoop": "Hadoop", "ETL Developer": "ETL Developer",
  "DotNet Developer": "DotNet Developer", "Blockchain": "Blockchain", "Testing": "Testing"}
LIVECAREER_MAP = {"INFORMATION-TECHNOLOGY": "Information Technology", "BUSINESS-DEVELOPMENT": "Business Development",
  "FINANCE": "Finance", "ADVOCATE": "Advocate", "ACCOUNTANT": "Accountant", "ENGINEERING": "Engineering",
  "CHEF": "Food and Beverages", "AVIATION": "Aviation", "FITNESS": "Health and Fitness", "SALES": "Sales",
  "BANKING": "Banking", "HEALTHCARE": "Healthcare", "CONSULTANT": "Consultant", "CONSTRUCTION": "Building and Construction",
  "PUBLIC-RELATIONS": "Public Relations", "HR": "Human Resources", "DESIGNER": "Designing", "ARTS": "Arts",
  "TEACHER": "Education", "APPAREL": "Apparel", "DIGITAL-MEDIA": "Digital Media", "AGRICULTURE": "Agriculture",
  "AUTOMOBILE": "Automobile", "BPO": "BPO"}
SYNTH_MAP = {"data scientist": "Data Science", "devops engineer": "DevOps", "business analyst": "Business Analyst",
  "human resources specialist": "Human Resources", "hr specialist": "Human Resources", "database administrator": "Database",
  "blockchain developer": "Blockchain", "qa engineer": "Testing", "cybersecurity analyst": "Network Security Engineer",
  "cybersecurity specialist": "Network Security Engineer", "graphic designer": "Designing"}
def canon(row):
    s, l = row.source, row.label_raw
    if s == "kaggle": return KAGGLE_MAP.get(l)
    if s == "livecareer": return LIVECAREER_MAP.get(l)
    if s == "resumeatlas": return l                       # ResumeAtlas names are the canonical vocabulary
    if s == "synthetic_llm": return SYNTH_MAP.get(str(l).lower())
    return None
df["label"] = df.apply(canon, axis=1)

# ---- clusters of exact/near duplicates among benchmark corpora only (no chaining through other corpora) ----
B = df[df.source.isin(BENCH_SOURCES) & df.label.notna()].copy()
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
bench_u = np.isin(Uh, B.h.unique())
bp = pairs[bench_u[pairs["i"]] & bench_u[pairs["j"]]]
_, comp = connected_components(coo_matrix((np.ones(len(bp)), (bp["i"], bp["j"])), shape=(n, n)), directed=False)
hidx = {h: i for i, h in enumerate(Uh)}
B["cluster"] = B.h.map(lambda h: int(comp[hidx[h]]))
prio = {s: i for i, s in enumerate(BENCH_SOURCES)}
B["prio"] = B.source.map(prio)

conflicts = B.groupby("cluster").label.nunique()
n_conflict = int((conflicts > 1).sum())
clean = (B[B.cluster.map(conflicts) == 1].sort_values(["cluster", "prio"]).drop_duplicates("cluster"))
counts = clean.label.value_counts()
dropped_fields = counts[counts < MIN_PER_CLASS].to_dict()
clean = clean[clean.label.map(counts) >= MIN_PER_CLASS].reset_index(drop=True)
FIELDS = sorted(clean.label.unique())
dirty = B[B.label.isin(FIELDS)].reset_index(drop=True)          # same fields, duplicates kept
le = LabelEncoder().fit(FIELDS)
clean["y"], dirty["y"] = le.transform(clean.label), le.transform(dirty.label)

bench_stats = {"raw_records": len(B), "clusters": int(B.cluster.nunique()), "label_conflict_clusters": n_conflict,
               "clean_records": len(clean), "fields": len(FIELDS), "dropped_small_fields": dropped_fields,
               "clean_by_source": clean.source.value_counts().to_dict(),
               "dirty_records_same_fields": len(dirty), "imbalance_ratio": round(clean.label.value_counts().max() / clean.label.value_counts().min(), 2)}
save_json(bench_stats, "benchmark_stats")
clean[["source", "label_raw", "label", "h"]].to_csv(f"{OUT}/tables/clean_benchmark_index.csv", index=False)
print(json.dumps(bench_stats, indent=1))

plt.figure(figsize=(7.2, 2.6))
vc = clean.groupby(["label", "source"]).size().unstack(fill_value=0).loc[clean.label.value_counts().index]
vc.plot(kind="bar", stacked=True, ax=plt.gca(), width=0.8, color=["#2a5d9f", "#d9822b", "#8a8a8a"][:vc.shape[1]])
plt.ylabel("unique résumés"); plt.xlabel(""); plt.legend(frameon=False, fontsize=7); plt.xticks(fontsize=6)
savefig("benchmark_distribution")
""")

md("## E1 — Reproducing the original 2024 pipeline and measuring its leakage")
code(r"""
def clean_resume(txt):          # verbatim from the 2024 notebook
    t = re.sub(r'http\S+\s', ' ', txt); t = re.sub('RT|cc', ' ', t); t = re.sub(r'#\S+\s', ' ', t)
    t = re.sub(r'@\S+', '  ', t)
    t = re.sub('[%s]' % re.escape('''!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~'''), ' ', t)
    t = re.sub(r'[^\x00-\x7f]', ' ', t); return re.sub(r'\s+', ' ', t)
if orig is not None:
    o = orig.copy(); o["Resume"] = o.Resume.astype(str).map(clean_resume)
    yo = LabelEncoder().fit_transform(o.Category)
    tf0 = TfidfVectorizer(stop_words="english"); Xo = tf0.fit_transform(o.Resume)        # fitted on ALL data (as in 2024)
    idx = np.arange(len(o))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42)
    m0 = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)).fit(Xo[tr], yo[tr]); p0 = m0.predict(Xo[te])
    oh = o.Resume.map(lambda s: hashlib.md5(norm(s).encode()).hexdigest()).values
    leak = np.isin(oh[te], oh[tr])
    rep = {"reproduced_test_accuracy": round(accuracy_score(yo[te], p0), 4),
           "reproduced_train_accuracy": round(accuracy_score(yo[tr], m0.predict(Xo[tr])), 4),
           "reproduced_weighted_f1": round(f1_score(yo[te], p0, average="weighted"), 4),
           "test_docs": int(len(te)), "test_docs_with_exact_copy_in_train": int(leak.sum()), "leak_rate": round(leak.mean(), 4),
           "accuracy_on_leaked_test_docs": round(accuracy_score(yo[te][leak], p0[leak]), 4) if leak.any() else None,
           "accuracy_on_unseen_test_docs": round(accuracy_score(yo[te][~leak], p0[~leak]), 4) if (~leak).any() else None,
           "unique_texts_in_original": int(len(set(oh))), "records_in_original": int(len(o))}

    # same pipeline, honest protocol: de-duplicated (exact), vectoriser fitted inside folds, stratified 5-fold
    od = o.assign(h=oh, y=yo).drop_duplicates("h").reset_index(drop=True)
    vcnt = od.y.value_counts(); od = od[od.y.map(vcnt) >= FOLDS].reset_index(drop=True)
    accs, f1s = [], []
    for trn, tst in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(od, od.y):
        v = TfidfVectorizer(stop_words="english"); Xa = v.fit_transform(od.Resume[trn]); Xb = v.transform(od.Resume[tst])
        pr = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)).fit(Xa, od.y[trn]).predict(Xb)
        accs.append(accuracy_score(od.y[tst], pr)); f1s.append(f1_score(od.y[tst], pr, average="macro"))
    rep.update({"dedup_records": len(od), "honest_cv_accuracy_mean": round(np.mean(accs), 4), "honest_cv_accuracy_std": round(np.std(accs), 4),
                "honest_cv_macro_f1_mean": round(np.mean(f1s), 4), "honest_cv_macro_f1_std": round(np.std(f1s), 4)})
    save_json(rep, "E1_reproduction"); print(json.dumps(rep, indent=1))
""")

md("## Shared evaluation helpers")
code(r"""
def scores_of(model, X):
    for fn in ("predict_proba", "decision_function"):
        if hasattr(model, fn):
            try: return getattr(model, fn)(X)
            except Exception: pass
    return None
def metric_row(y, pred, S=None):
    r = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
         "weighted_f1": f1_score(y, pred, average="weighted"), "balanced_acc": balanced_accuracy_score(y, pred)}
    if S is not None and S.ndim == 2 and S.shape[1] >= 3:
        top3 = np.argsort(-S, axis=1)[:, :3]; r["top3_acc"] = float(np.mean([y[i] in top3[i] for i in range(len(y))]))
    return r
def tfidf_bench():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000, dtype=np.float32)

skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
FOLD_IDX = list(skf.split(clean, clean.y))
y_all = clean.y.values
""")

md("### Launch transformer fine-tuning in the background (one worker per GPU)")
code(r'''
WORKER = r"""
import os, sys, json, math, time, pickle, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
S = pickle.load(open(sys.argv[1], "rb")); jobs = json.loads(sys.argv[2]); ftdir = sys.argv[3]
texts, y, folds, C = S["texts"], np.asarray(S["y"]), S["folds"], S["cfg"]; nlab = int(y.max()) + 1
dev = "cuda"; yt = torch.as_tensor(y, dtype=torch.long)
for model_name, fi in jobs:
    tag = model_name.replace("/", "_"); trn, tst = folds[fi]
    if os.path.exists(f"{ftdir}/{tag}__fold{fi}.npz"): print("SKIP (checkpoint exists)", tag, fi, flush=True); continue
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = tok(texts, truncation=True, max_length=C["maxlen"])
    def batches(ids, bs, shuffle):
        ids = np.random.permutation(ids) if shuffle else np.asarray(ids)
        for a in range(0, len(ids), bs):
            b = ids[a:a + bs]
            f = tok.pad({"input_ids": [enc["input_ids"][i] for i in b], "attention_mask": [enc["attention_mask"][i] for i in b]}, return_tensors="pt")
            yield b, {k: v.to(dev) for k, v in f.items()}
    torch.manual_seed(C["seed"]); np.random.seed(C["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=nlab).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C["lr"], weight_decay=0.01)
    steps = C["epochs"] * math.ceil(len(trn) / C["bs"]); sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda"); t0 = time.time()
    for ep in range(C["epochs"]):
        model.train(); tot = n = 0
        for b, f in batches(trn, C["bs"], True):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(**f).logits.float(), yt[torch.as_tensor(b)].to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item(); n += 1
        print(f"{model_name} fold {fi} epoch {ep+1}/{C['epochs']} mean loss {tot/n:.4f}", flush=True)
    fit_s = time.time() - t0; model.eval(); out = np.zeros((len(tst), nlab), np.float32); t1 = time.time()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        pos = 0
        for b, f in batches(tst, C["bs"] * 2, False):
            lg = model(**f).logits.float().cpu().numpy(); out[pos:pos + len(b)] = lg; pos += len(b)
    np.savez(f"{ftdir}/{tag}__fold{fi}.npz", logits=out, tst=np.asarray(tst), fit_s=fit_s, inf_s=time.time() - t1)
    print(f"DONE {model_name} fold {fi} acc {(out.argmax(1) == y[tst]).mean():.4f} ({fit_s/60:.1f} min)", flush=True)
    del model, opt; torch.cuda.empty_cache()
"""
import subprocess, pickle
FT_PROCS, FT_DIR = [], f"{OUT}/finetune"
N_GPU = torch.cuda.device_count() if torch is not None else 0
if RUN_FINETUNE and N_GPU:
    os.makedirs(FT_DIR, exist_ok=True)
    nf = len(FOLD_IDX) if FT_FOLDS is None else FT_FOLDS
    pickle.dump({"texts": clean.norm.tolist(), "y": y_all.tolist(), "folds": [(a.tolist(), b.tolist()) for a, b in FOLD_IDX],
                 "cfg": {"maxlen": FT_MAXLEN, "seed": SEED, "lr": FT_LR, "epochs": FT_EPOCHS, "bs": FT_BS}}, open(f"{FT_DIR}/shared.pkl", "wb"))
    open(f"{FT_DIR}/ft_worker.py", "w").write(WORKER)
    import shutil                                  # resume: copy fold checkpoints shipped with the input data
    for sub, dst in [("finetune_ckpt", FT_DIR), ("finetune_dirty_ckpt", f"{OUT}/finetune_dirty")]:
        os.makedirs(dst, exist_ok=True)
        for root in ["/kaggle/input", os.environ.get("NIRNAYA_DATA", "."), os.environ.get("NIRNAYA_DATA", ".") + "/.."]:
            for fn in glob.glob(f"{root}/**/{sub}/*.npz", recursive=True):
                if not os.path.exists(f"{dst}/{os.path.basename(fn)}"): shutil.copy(fn, dst)
        print(sub, "->", len(glob.glob(f"{dst}/*.npz")), "fold checkpoints available")
    jobs = [(m, fi) for fi in range(nf) for m in (FT_MODELS if fi % 2 == 0 else FT_MODELS[::-1])]   # balances model cost across GPUs
    for g in range(N_GPU):
        mine = jobs[g::N_GPU]
        if not mine: continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false")
        FT_PROCS.append(subprocess.Popen(["python", "-u", f"{FT_DIR}/ft_worker.py", f"{FT_DIR}/shared.pkl", json.dumps(mine), FT_DIR],
                                         stdout=open(f"{FT_DIR}/worker_gpu{g}.log", "w"), stderr=subprocess.STDOUT, env=env))
        print(f"GPU {g}: {len(mine)} fine-tuning jobs -> {FT_DIR}/worker_gpu{g}.log")
''')

md("## E2 — *k*-NN sensitivity: neighbourhood size, distance metric, vote weighting")
code(r"""
KS = [1, 3, 5, 7, 9, 15, 25, 51] if not QUICK else [1, 5, 15]
rows = []
for fi, (trn, tst) in enumerate(FOLD_IDX):
    v = tfidf_bench(); Xa = v.fit_transform(clean.norm.values[trn]); Xb = v.transform(clean.norm.values[tst])
    for metric in ["euclidean", "cosine"]:
        for w in ["uniform", "distance"]:
            for kk in KS:
                pr = KNeighborsClassifier(n_neighbors=kk, metric=metric, weights=w, algorithm="brute").fit(Xa, y_all[trn]).predict(Xb)
                rows.append({"fold": fi, "metric": metric, "weights": w, "k": kk, **metric_row(y_all[tst], pr)})
E2 = pd.DataFrame(rows); E2.to_csv(f"{OUT}/tables/E2_knn_sweep_folds.csv", index=False)
E2s = E2.groupby(["metric", "weights", "k"])[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
E2s.to_csv(f"{OUT}/tables/E2_knn_sweep.csv"); print(E2s)
plt.figure(figsize=(3.5, 2.4))
for (m, w), g in E2.groupby(["metric", "weights"]):
    s = g.groupby("k").macro_f1.agg(["mean", "std"])
    plt.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3, capsize=2, lw=1, label=f"{m}, {w}")
plt.xscale("log"); plt.xticks(KS, KS); plt.xlabel("k (neighbours)"); plt.ylabel("macro-F1 (5-fold)"); plt.legend(frameon=False, fontsize=6.5)
savefig("E2_knn_sweep")
""")

md("## E3 — Main benchmark (5-fold stratified CV on the de-duplicated benchmark)")
code(r"""
SPARSE = {
  "kNN (2024 config)": None,                                    # handled specially: unigram + English stop-words, OvR, k=5
  "kNN (tuned)": (KNeighborsClassifier(algorithm="brute", metric="cosine"),
                  {"n_neighbors": [3, 5, 9, 15, 25], "weights": ["uniform", "distance"]}),
  "Multinomial NB": (MultinomialNB(), {"alpha": [0.01, 0.03, 0.1, 0.3]}),
  "Logistic regression": (LogisticRegression(C=10, max_iter=3000), None),   # fixed C: lbfgs on 300k features is too slow to grid-search
  "Linear SVM": (LinearSVC(), {"C": [0.1, 0.3, 1, 3]}),
}
results, OOF, OOF_S, BEST_PARAMS = [], {}, {}, defaultdict(list)
def record(name, fi, tst, pr, S, fit_s, inf_s):
    OOF.setdefault(name, np.full(len(clean), -1)); OOF[name][tst] = pr
    if S is not None:
        OOF_S.setdefault(name, np.zeros((len(clean), len(FIELDS)), np.float32)); OOF_S[name][tst] = S
    results.append({"model": name, "fold": fi, **metric_row(y_all[tst], pr, S), "fit_s": fit_s, "infer_ms_per_doc": 1000 * inf_s / len(tst)})
    if _CK["on"]: _CK["recs"].append((name, fi, tst, pr, S, fit_s, inf_s))

# ---- per-fold checkpoints: a resumed run reloads finished folds instead of recomputing them ----
import pickle
CKPT = f"{OUT}/ckpt"; os.makedirs(CKPT, exist_ok=True); _CK = {"on": False, "recs": [], "params": {}}
def ck_begin(): _CK.update(on=True, recs=[], params={})
def ck_param(k, v): BEST_PARAMS[k].append(v); _CK["params"].setdefault(k, []).append(v)
def ck_end(key):
    pickle.dump({"recs": _CK["recs"], "params": _CK["params"]}, open(f"{CKPT}/{key}.pkl", "wb")); _CK["on"] = False
def ck_load(key):
    fn = f"{CKPT}/{key}.pkl"
    if not os.path.exists(fn): return False
    z = pickle.load(open(fn, "rb"))
    for a in z["recs"]: record(*a)
    for k, v in z["params"].items(): BEST_PARAMS[k].extend(v)
    print("restored checkpoint", key); return True

for fi, (trn, tst) in enumerate(FOLD_IDX):
    if ck_load(f"E3_sparse_fold{fi}"): continue
    ck_begin()
    v = tfidf_bench(); t = time.time(); Xa = v.fit_transform(clean.norm.values[trn]); vec_s = time.time() - t
    Xb = v.transform(clean.norm.values[tst])
    for name, spec in SPARSE.items():
        t = time.time()
        if spec is None:
            v0 = TfidfVectorizer(stop_words="english"); A0 = v0.fit_transform(clean.norm.values[trn])
            mdl = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5)).fit(A0, y_all[trn]); fit_s = time.time() - t
            t = time.time(); B0 = v0.transform(clean.norm.values[tst]); pr = mdl.predict(B0); S = scores_of(mdl, B0)
        else:
            est, grid = spec
            if grid is None:
                from sklearn.base import clone
                mdl = clone(est).fit(Xa, y_all[trn])
            else:
                gs = GridSearchCV(est, grid, cv=3, scoring="f1_macro", n_jobs=-1).fit(Xa, y_all[trn]); mdl = gs.best_estimator_
                ck_param(name, gs.best_params_)
            fit_s = time.time() - t + vec_s
            t = time.time(); pr = mdl.predict(Xb); S = scores_of(mdl, Xb)
        record(name, fi, tst, pr, S, fit_s, time.time() - t)
    ck_end(f"E3_sparse_fold{fi}"); print(f"fold {fi}: sparse models done")
save_json(BEST_PARAMS, "E3_best_params_sparse")
""")

code(r"""
# ---------- frozen sentence embeddings (+ LR / + kNN) ----------
EMB = {}
if RUN_EMBED:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        os.system("pip -q install sentence-transformers"); from sentence_transformers import SentenceTransformer
    def embed_docs(texts, model, words=200, max_chunks=8):
        chunks, owner = [], []
        for i, t in enumerate(texts):
            w = t.split()
            for c in range(0, min(len(w), words * max_chunks), words):
                chunks.append(" ".join(w[c:c + words])); owner.append(i)
        E = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        owner = np.array(owner); out = np.zeros((len(texts), E.shape[1]), np.float32)
        np.add.at(out, owner, E); out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out
    for mname in EMB_MODELS:
        short = mname.split("/")[-1]; efn = f"{CKPT}/emb_{short}.npz"
        if os.path.exists(efn):
            z = np.load(efn); EMB[mname] = z["E"]; enc_s = float(z["enc_s"]); print("restored embeddings", short)
        else:
            t = time.time(); st = SentenceTransformer(mname, device=DEVICE)
            EMB[mname] = embed_docs(clean.norm.tolist(), st); enc_s = (time.time() - t) / len(clean); del st
            np.savez(efn, E=EMB[mname], enc_s=enc_s)
        for fi, (trn, tst) in enumerate(FOLD_IDX):
            if ck_load(f"E3_emb_{short}_fold{fi}"): continue
            ck_begin()
            Xa, Xb = EMB[mname][trn], EMB[mname][tst]
            for head, est, grid in [("LR", LogisticRegression(max_iter=3000), {"C": [1, 10, 100]}),
                                    ("kNN", KNeighborsClassifier(metric="cosine", algorithm="brute"), {"n_neighbors": [5, 15, 25], "weights": ["distance"]})]:
                t = time.time(); gs = GridSearchCV(est, grid, cv=3, scoring="f1_macro", n_jobs=-1).fit(Xa, y_all[trn]); fit_s = time.time() - t
                ck_param(f"{short}+{head}", gs.best_params_)
                t = time.time(); pr = gs.best_estimator_.predict(Xb); S = scores_of(gs.best_estimator_, Xb)
                record(f"{short} + {head}", fi, tst, pr, S, fit_s, time.time() - t + enc_s * len(tst))
            ck_end(f"E3_emb_{short}_fold{fi}")
        print(mname, "done")
""")

code(r"""
# ---------- collect fine-tuned transformer results from the GPU workers ----------
if FT_PROCS:
    while any(p.poll() is None for p in FT_PROCS):
        time.sleep(30)
    for g, p in enumerate(FT_PROCS):
        print(f"GPU worker {g} exit code {p.returncode}")
        print("".join(open(f"{FT_DIR}/worker_gpu{g}.log").readlines()[-6:]))
    for fn in sorted(glob.glob(f"{FT_DIR}/*__fold*.npz")):
        tag, fi = re.match(r"(.+)__fold(\d+)\.npz", os.path.basename(fn)).groups(); z = np.load(fn)
        S, tst = z["logits"], z["tst"]
        record(f"{tag} (fine-tuned)", int(fi), tst, S.argmax(1), S, float(z["fit_s"]), float(z["inf_s"]))
""")

code(r"""
E3 = pd.DataFrame(results); E3.to_csv(f"{OUT}/tables/E3_benchmark_folds.csv", index=False)
agg = E3.groupby("model").agg(["mean", "std"]).drop(columns="fold", level=0)
cols = ["accuracy", "macro_f1", "weighted_f1", "balanced_acc", "top3_acc", "fit_s", "infer_ms_per_doc"]
E3s = pd.DataFrame({c: agg[c]["mean"].round(4).astype(str) + " ± " + agg[c]["std"].round(4).astype(str) for c in cols if c in agg})
E3s = E3s.loc[agg["macro_f1"]["mean"].sort_values(ascending=False).index]
E3s.to_csv(f"{OUT}/tables/E3_benchmark.csv"); print(E3s.to_string())
save_json(BEST_PARAMS, "E3_best_params_all")
for name, arr in OOF.items():
    np.save(f"{OUT}/oof/{re.sub('[^A-Za-z0-9]+', '_', name)}.npy", arr)
np.save(f"{OUT}/oof/y_true.npy", y_all)

m = agg["macro_f1"]["mean"].sort_values(); s = agg["macro_f1"]["std"][m.index]
plt.figure(figsize=(3.5, 0.28 * len(m) + 0.6))
plt.barh(range(len(m)), m, xerr=s, color=["#d9822b" if "kNN" in n else "#2a5d9f" for n in m.index], capsize=2)
plt.yticks(range(len(m)), m.index, fontsize=7); plt.xlabel("macro-F1 (mean ± sd, 5-fold)"); plt.xlim(max(0, m.min() - .1), 1)
savefig("E3_benchmark")
""")

md("## E4 — How much do duplicates inflate the scores?")
code(r"""
# identical, fixed hyper-parameters on both versions of the data so only the data protocol differs
E4_MODELS = lambda: [("kNN (k=9, cosine)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                     ("kNN (2024: k=5, Euclid)", KNeighborsClassifier(n_neighbors=5)),
                     ("Multinomial NB", MultinomialNB(alpha=0.03)), ("Linear SVM", LinearSVC(C=1))]
rows = []
dsk = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
for tag, data, splits in [("dirty", dirty, list(dsk.split(dirty, dirty.y))), ("clean", clean, FOLD_IDX)]:
    yd = data.y.values
    for fi, (trn, tst) in enumerate(splits):
        v = tfidf_bench(); Xa = v.fit_transform(data.norm.values[trn]); Xb = v.transform(data.norm.values[tst])
        seen = np.isin(data.h.values[tst], data.h.values[trn]).mean()
        for name, est in E4_MODELS():
            pr = est.fit(Xa, yd[trn]).predict(Xb)
            rows.append({"protocol": tag, "model": name, "fold": fi, "accuracy": accuracy_score(yd[tst], pr),
                         "macro_f1": f1_score(yd[tst], pr, average="macro"), "test_exact_seen_in_train": seen})
E4f = pd.DataFrame(rows); E4f.to_csv(f"{OUT}/tables/E4_inflation_folds.csv", index=False)
E4 = E4f.groupby(["model", "protocol"])[["accuracy", "macro_f1", "test_exact_seen_in_train"]].mean().unstack("protocol")
E4.columns = [f"{p}_{m}" for m, p in E4.columns]
E4["inflation_accuracy_pp"] = 100 * (E4.dirty_accuracy - E4.clean_accuracy)
E4["inflation_macro_f1_pp"] = 100 * (E4.dirty_macro_f1 - E4.clean_macro_f1)
E4.round(4).to_csv(f"{OUT}/tables/E4_inflation.csv"); print(E4.round(4))
plt.figure(figsize=(3.5, 2.2)); x = np.arange(len(E4)); w = .38
plt.bar(x - w/2, E4.dirty_macro_f1, w, label="duplicates kept (random split)", color="#8a8a8a")
plt.bar(x + w/2, E4.clean_macro_f1, w, label="de-duplicated", color="#2a5d9f")
plt.xticks(x, E4.index, fontsize=7); plt.ylabel("macro-F1"); plt.ylim(0, 1); plt.legend(frameon=False, fontsize=6.5)
savefig("E4_inflation")
""")

md("## E5 — Cross-corpus generalisation (train on one corpus, test on another)")
code(r"""
def fit_eval(tr_df, te_df, fields, kind, emb=None):
    a = tr_df[tr_df.label.isin(fields)]; b = te_df[te_df.label.isin(fields)]
    l2 = LabelEncoder().fit(fields); ya, yb = l2.transform(a.label), l2.transform(b.label)
    if kind == "emb":
        Xa, Xb = emb[a.index], emb[b.index]; est = LogisticRegression(C=10, max_iter=3000)
    else:
        v = tfidf_bench(); Xa = v.fit_transform(a.norm); Xb = v.transform(b.norm)
        est = LinearSVC(C=1) if kind == "svm" else KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")
    pr = est.fit(Xa, ya).predict(Xb)
    return {"n_train": len(a), "n_test": len(b), "fields": len(fields), "accuracy": accuracy_score(yb, pr), "macro_f1": f1_score(yb, pr, average="macro")}
rows = []; emb0 = EMB.get(EMB_MODELS[0]) if EMB else None
srcs = [s for s in BENCH_SOURCES if (clean.source == s).sum() > 0]
for s_tr in srcs:
    for s_te in srcs:
        if s_tr == s_te: continue
        A_, B_ = clean[clean.source == s_tr], clean[clean.source == s_te]
        shared = sorted(set(A_.label) & set(B_.label))
        shared = [f for f in shared if (A_.label == f).sum() >= 5 and (B_.label == f).sum() >= 5]
        if len(shared) < 3: continue
        for kind in ["knn", "svm"] + (["emb"] if emb0 is not None else []):
            rows.append({"train": s_tr, "test": s_te, "model": kind, **fit_eval(A_, B_, shared, kind, emb0)})
E5 = pd.DataFrame(rows); E5.round(4).to_csv(f"{OUT}/tables/E5_cross_corpus.csv", index=False); print(E5.round(3).to_string())
""")

md("## E6 — Real-trained models on LLM-generated résumés")
code(r"""
syn = df[(df.source == "synthetic_llm") & df.label.isin(FIELDS)].drop_duplicates("h")
E6 = {"n_synthetic_test": len(syn), "fields": sorted(syn.label.unique())}
if len(syn):
    ys = le.transform(syn.label)
    v = tfidf_bench(); Xa = v.fit_transform(clean.norm); Xs = v.transform(syn.norm)
    for name, est in [("kNN (tuned)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                      ("Linear SVM", LinearSVC(C=1))]:
        pr = est.fit(Xa, y_all).predict(Xs)
        E6[name] = {"accuracy": accuracy_score(ys, pr), "macro_f1_present_fields": f1_score(ys, pr, average="macro", labels=np.unique(ys))}
    if EMB:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(EMB_MODELS[0], device=DEVICE); Es = embed_docs(syn.norm.tolist(), st)
        pr = LogisticRegression(C=10, max_iter=3000).fit(EMB[EMB_MODELS[0]], y_all).predict(Es)
        E6[EMB_MODELS[0].split('/')[-1] + " + LR"] = {"accuracy": accuracy_score(ys, pr), "macro_f1_present_fields": f1_score(ys, pr, average="macro", labels=np.unique(ys))}
save_json(E6, "E6_synthetic_ood"); print(json.dumps(E6, indent=1, default=str))
""")

md("## E7 — Statistics: bootstrap confidence intervals and McNemar tests")
code(r"""
rng = np.random.default_rng(SEED); BOOT = 1000 if not QUICK else 200
full = {n: p for n, p in OOF.items() if (p >= 0).all()}          # models evaluated on every fold
base = "kNN (2024 config)"; ci_rows = []
for n, p in full.items():
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(p), len(p)); bs.append(f1_score(y_all[i], p[i], average="macro"))
    row = {"model": n, "macro_f1": f1_score(y_all, p, average="macro"), "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)}
    if n != base:
        b_ = int(((p == y_all) & (full[base] != y_all)).sum()); c_ = int(((p != y_all) & (full[base] == y_all)).sum())
        row.update({"vs_kNN2024_wins": b_, "vs_kNN2024_losses": c_, "mcnemar_p": binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else 1.0})
    ci_rows.append(row)
E7 = pd.DataFrame(ci_rows).sort_values("macro_f1", ascending=False)
E7.round(5).to_csv(f"{OUT}/tables/E7_stats.csv", index=False); print(E7.round(4).to_string())
""")

md("## E8 — Error analysis, learning curves and explanations")
code(r"""
best_sparse = max([n for n in full if n in SPARSE], key=lambda n: f1_score(y_all, full[n], average="macro"))
best_all = E7.model.iloc[0]
pcf = pd.DataFrame({"field": FIELDS, "support": np.bincount(y_all, minlength=len(FIELDS))})
for n in dict.fromkeys(["kNN (2024 config)", "kNN (tuned)", best_sparse, best_all]):
    pcf[n] = f1_score(y_all, full[n], average=None, labels=range(len(FIELDS)))
pcf = pcf.sort_values(best_all); pcf.round(4).to_csv(f"{OUT}/tables/E8_per_class_f1.csv", index=False)

cm = confusion_matrix(y_all, full[best_all], labels=range(len(FIELDS)))
off = [(FIELDS[i], FIELDS[j], int(cm[i, j]), cm[i, j] / cm[i].sum()) for i in range(len(FIELDS)) for j in range(len(FIELDS)) if i != j and cm[i, j]]
top_conf = pd.DataFrame(sorted(off, key=lambda r: -r[2])[:15], columns=["true", "predicted", "count", "rate"])
top_conf.round(4).to_csv(f"{OUT}/tables/E8_top_confusions.csv", index=False); print(top_conf.to_string())
cmn = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(7, 6)); plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(len(FIELDS)), FIELDS, rotation=90, fontsize=5.5); plt.yticks(range(len(FIELDS)), FIELDS, fontsize=5.5)
plt.xlabel("predicted"); plt.ylabel("true"); plt.colorbar(fraction=0.03); plt.title(f"Row-normalised confusion — {best_all}", fontsize=8)
savefig("E8_confusion")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
x = np.arange(len(pcf))
for off_, n, c in [(-.27, "kNN (2024 config)", "#d9822b"), (0, best_sparse, "#8a8a8a"), (.27, best_all, "#2a5d9f")]:
    ax.bar(x + off_, pcf[n], .27, label=n, color=c)
ax.set_xticks(x); ax.set_xticklabels(pcf.field, rotation=90, fontsize=6); ax.set_ylabel("F1"); ax.legend(frameon=False, fontsize=6.5, ncol=3)
savefig("E8_per_class_f1")

# learning curves on fold 0
trn, tst = FOLD_IDX[0]; FR = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]; lc_rows = []
rs = np.random.default_rng(SEED)
for fr in FR:
    sub = rs.choice(trn, int(len(trn) * fr), replace=False)
    v = tfidf_bench(); Xa = v.fit_transform(clean.norm.values[sub]); Xb = v.transform(clean.norm.values[tst])
    for name, est in [("kNN (tuned)", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute")),
                      ("Linear SVM", LinearSVC(C=1))]:
        est.fit(Xa, y_all[sub])
        lc_rows.append({"fraction": fr, "n_train": len(sub), "model": name, "train_macro_f1": f1_score(y_all[sub], est.predict(Xa), average="macro"),
                        "test_macro_f1": f1_score(y_all[tst], est.predict(Xb), average="macro")})
    if EMB:
        E_ = EMB[EMB_MODELS[0]]; est = LogisticRegression(C=10, max_iter=3000).fit(E_[sub], y_all[sub])
        lc_rows.append({"fraction": fr, "n_train": len(sub), "model": EMB_MODELS[0].split('/')[-1] + " + LR",
                        "train_macro_f1": f1_score(y_all[sub], est.predict(E_[sub]), average="macro"), "test_macro_f1": f1_score(y_all[tst], est.predict(E_[tst]), average="macro")})
LC = pd.DataFrame(lc_rows); LC.round(4).to_csv(f"{OUT}/tables/E8_learning_curves.csv", index=False)
plt.figure(figsize=(3.5, 2.4))
for (n, g), c in zip(LC.groupby("model"), ["#d9822b", "#2a5d9f", "#5aa469"]):
    plt.plot(g.n_train, g.test_macro_f1, "o-", ms=3, color=c, label=f"{n} (test)"); plt.plot(g.n_train, g.train_macro_f1, "--", color=c, lw=.8)
plt.xlabel("training résumés"); plt.ylabel("macro-F1"); plt.legend(frameon=False, fontsize=6.5); savefig("E8_learning_curves")

# explanations: most indicative terms per field (linear SVM on all data) + one k-NN evidence example
v = tfidf_bench(); Xall = v.fit_transform(clean.norm); svm = LinearSVC(C=1).fit(Xall, y_all); vocab = np.array(v.get_feature_names_out())
top_terms = pd.DataFrame({FIELDS[c]: vocab[np.argsort(-svm.coef_[c])[:10]] for c in range(len(FIELDS))}).T
top_terms.to_csv(f"{OUT}/tables/E8_top_terms_per_field.csv"); print(top_terms.head(10))
knn = KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute").fit(Xall[trn], y_all[trn])
qi = tst[0]; dist, nb = knn.kneighbors(Xall[qi]); ex = {"query_true_field": FIELDS[y_all[qi]], "predicted": FIELDS[knn.predict(Xall[qi])[0]],
      "neighbours": [{"field": FIELDS[y_all[trn][j]], "cosine_similarity": round(float(1 - d), 3)} for d, j in zip(dist[0], nb[0])]}
save_json(ex, "E8_knn_explanation_example"); print(json.dumps(ex, indent=1, default=str))
""")

md("## E9 — Export the deployable model for the web app")
code(r"""
from sklearn.pipeline import Pipeline
svmC = pd.Series([p["C"] for p in BEST_PARAMS["Linear SVM"]]).mode()[0] if BEST_PARAMS.get("Linear SVM") else 1
final = Pipeline([("tfidf", tfidf_bench()), ("clf", CalibratedClassifierCV(LinearSVC(C=svmC), cv=3))]).fit(clean.norm, y_all)
joblib.dump(final, f"{OUT}/model/nirnaya_tfidf_linearsvm_calibrated.joblib", compress=3)
knn_final = Pipeline([("tfidf", tfidf_bench()), ("clf", KNeighborsClassifier(n_neighbors=9, weights="distance", metric="cosine", algorithm="brute"))]).fit(clean.norm, y_all)
joblib.dump(knn_final, f"{OUT}/model/nirnaya_tfidf_knn.joblib", compress=3)
save_json({"fields": FIELDS, "normalise": "lowercase, non-alphanumerics -> space, collapse whitespace",
           "svm_C": float(svmC), "sklearn": __import__("sklearn").__version__}, "model/model_card")
t = time.time(); final.predict(clean.norm[:200]); print("inference ms/doc:", 1000 * (time.time() - t) / 200)
""")

md("## E10-E13 - NLP extras (title/label leakage, corpus divergence, representation inflation, document length)")
_E10 = Path(__file__).with_name("run_e10_title_leakage.py").read_text(encoding="utf-8")
_EXT = Path(__file__).with_name("run_nlp_extras.py").read_text(encoding="utf-8")
_SRC = Path(__file__).read_text(encoding="utf-8")
_MAPS = _SRC[_SRC.index("KAGGLE_MAP = {"):_SRC.index("def canon(row):")] + "def canon(row):\n    pass\n"
code("import subprocess, sys\n"
     f"_scripts = {{'run_e10_title_leakage.py': {_E10!r}, 'run_nlp_extras.py': {_EXT!r}, 'run_full.py': {_MAPS!r}}}\n"
     + r"""
SD = OUT.rstrip("/") + "_scripts"; os.makedirs(SD, exist_ok=True)
for fn, src in _scripts.items(): open(f"{SD}/{fn}", "w", encoding="utf-8").write(src)
env = dict(os.environ, NIRNAYA_DATA=os.path.dirname(find("livecareer.parquet")), NIRNAYA_OUT=OUT,
           FT_MODELS=",".join(FT_MODELS), NIRNAYA_QUICK="1" if QUICK else "0")
for fn in ["run_e10_title_leakage.py", "run_nlp_extras.py"]:
    t = time.time(); r = subprocess.run([sys.executable, "-u", f"{SD}/{fn}"], env=env, capture_output=True, text=True)
    open(f"{OUT}/{fn[:-3]}.log", "w").write(r.stdout + r.stderr)
    print(fn, "exit", r.returncode, f"{time.time()-t:.0f}s"); print((r.stdout + r.stderr)[-3000:])
""")

code(r"""
summary = {"benchmark": bench_stats, "reproduction": rep,
           "benchmark_macro_f1": E7.set_index("model")[["macro_f1", "ci_low", "ci_high"]].round(4).to_dict("index"),
           "best_model": best_all, "best_sparse_model": best_sparse,
           "settings": {"QUICK": QUICK, "FOLDS": FOLDS, "NEAR_DUP_TH": NEAR_DUP_TH, "MIN_PER_CLASS": MIN_PER_CLASS,
                        "EMB_MODELS": EMB_MODELS, "FT_MODELS": FT_MODELS if RUN_FINETUNE else None, "device": DEVICE}}
save_json(summary, "SUMMARY"); print(json.dumps(summary, indent=1, default=str))
zp = OUT.rstrip("/") + ".zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(OUT):
        for fn in fs: z.write(os.path.join(r, fn), os.path.relpath(os.path.join(r, fn), os.path.dirname(OUT)))
print("Download:", zp)
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
out = Path(__file__).with_name("nirnaya_research.ipynb"); nbf.write(nb, out); print("wrote", out)
