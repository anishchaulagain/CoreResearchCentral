"""E16d - population size of each cosine band (for weighting the E16a annotation sample). Same data and TF-IDF as run_e16_validation.py."""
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

# ---- E16d: number of benchmark-corpus pairs (i < j) in each annotation band, over ALL pairs, for population weighting ----
EDGES = [0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 1.01]
NAMES = ["[0.30,0.50)", "[0.50,0.70)", "[0.70,0.80)", "[0.80,0.85)", "[0.85,0.90)", "[0.90,0.95)", "[0.95,1.00)"]
bidx = np.flatnonzero(BENCH); XB = X[bidx]; XBT = XB.T.tocsr(); cnt = np.zeros(len(NAMES), dtype=np.int64)
for a in range(0, len(bidx), 1024):
    S = np.asarray((XB[a:a + 1024] @ XBT).todense(), dtype=np.float32)
    r = np.arange(S.shape[0])[:, None] + a; c = np.arange(S.shape[1])[None, :]
    v = S[c > r]                                       # upper triangle only: each unordered pair once
    cnt += np.histogram(v, bins=EDGES)[0]
    if a % 8192 == 0: print("rows", a, "of", len(bidx), flush=True)
res = dict(zip(NAMES, map(int, cnt))); res["_note"] = "all unordered pairs of unique benchmark-corpus texts; same TF-IDF as E0/E16"
json.dump(res, open(f"{OUT}/band_counts.json", "w"), indent=1); print(res, flush=True)
