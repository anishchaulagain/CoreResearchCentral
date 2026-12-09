"""Recompute the paper's headline numbers from the published results only (no data, no GPU).

usage: python check_numbers.py          (from this folder; needs numpy, pandas, scipy, scikit-learn)

1. Fine-tuned transformers: macro-F1 over five training seeds, clean vs. duplicate-laden ("dirty") protocol,
   from the per-seed out-of-fold predictions in multiseed/.
2. Duplicate inflation of the lexical models over five fold splits (mean and t-based 95% CI, 4 df), from E19.
3. Lexical and embedding models on the clean benchmark: fold-mean macro-F1 and a 1,000-resample percentile
   bootstrap 95% CI over the pooled out-of-fold predictions in oof/.
"""
import os, glob
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)

print("1. Fine-tuned transformers, macro-F1 (mean ± SD over seeds)")
f = pd.read_csv(P("multiseed", "folds.csv"))
per_seed = f.groupby(["model", "protocol", "seed"]).macro_f1.mean().unstack("protocol")
for m, g in per_seed.groupby(level="model"):
    d = 100 * (g.dirty - g.clean)
    print(f"   {m:20s} clean {g.clean.mean():.3f} ± {g.clean.std():.3f}   dirty {g.dirty.mean():.3f} ± {g.dirty.std():.3f}"
          f"   inflation {d.mean():+.1f} pp (range {d.min():.1f} to {d.max():.1f}; {len(g)} seeds)")

print("\n2. Duplicate inflation over 5 fold splits, lexical models (pp of macro-F1)")
e = pd.read_csv(P("tables", "E19_repeated_cv_folds.csv"))
s = e.groupby(["model", "protocol", "split_seed"]).macro_f1.mean().unstack("protocol")
for m, g in s.groupby(level="model"):
    d = 100 * (g.dirty - g.clean); h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    print(f"   {m:26s} {d.mean():.1f} (95% CI {d.mean() - h:.1f} to {d.mean() + h:.1f}); smallest split {d.min():.1f}")

print("\n3. Clean benchmark, macro-F1 (fold mean, bootstrap 95% CI over pooled out-of-fold predictions)")
y = np.load(P("oof", "y_true.npy"))
fold = pd.read_csv(P("..", "benchmark", "benchmark_documents.csv")).cv_fold.values
rng = np.random.default_rng(42)
for fn in sorted(glob.glob(P("oof", "*.npy"))):
    name = os.path.basename(fn)[:-4]
    if name == "y_true":
        continue
    p = np.load(fn)
    fm = np.mean([f1_score(y[fold == k], p[fold == k], average="macro") for k in range(5)])
    boot = [f1_score(y[i], p[i], average="macro") for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"   {name:34s} {fm:.3f} [{lo:.3f}, {hi:.3f}]")
print("   (fine-tuned rows in oof/ are the first seed-42 run; the paper reports the five-seed mean from part 1)")
