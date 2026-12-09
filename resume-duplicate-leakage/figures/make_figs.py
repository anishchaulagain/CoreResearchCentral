"""Paper-specific figures redrawn from the experiment tables (the notebook's own figures are used for the rest).
Usage: python make_figs.py <results_dir (nirnaya_outputs)>"""
import sys, glob, re, os, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

RES = Path(sys.argv[1]); FIG = Path(__file__).with_name("figures"); FIG.mkdir(exist_ok=True)
DIRTY, CLEAN = "#c9731f", "#2a5d9f"           # validated pair (light surface): CVD dE 24, contrast >= 3:1
INK, MUTED = "#222222", "#6b6b6b"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

# ---------- Fig: duplicate inflation for every representation ----------
rows = []
E4 = pd.read_csv(RES / "tables" / "E4_inflation.csv", index_col=0)
NAME = {"kNN (2024: k=5, Euclid)": "k-NN (Euclidean, k=5)", "kNN (k=9, cosine)": "k-NN (k=9, cosine)",
        "Multinomial NB": "Multinomial NB", "Linear SVM": "Linear SVM",
        "bert-base-uncased (fine-tuned)": "BERT-base (fine-tuned)", "distilroberta-base (fine-tuned)": "DistilRoBERTa (fine-tuned)",
        "all-MiniLM-L6-v2 + LR": "MiniLM + LR"}
for m, r in E4.iterrows(): rows.append((NAME.get(m, m), r.dirty_macro_f1, r.clean_macro_f1))
e12 = RES / "tables" / "E12_representation_inflation.csv"
def seed_mean(prot, tag, y):
    # transformers: mean macro-F1 over every complete training seed in multiseed/ (same numbers as the paper's tables)
    out = []
    for d in sorted((RES / "multiseed").glob(f"ft_{prot}_seed*")):
        fs = glob.glob(str(d / f"{tag}__fold*.npz"))
        if len(fs) == 5 and len(list((RES / "multiseed" / d.name.replace(prot, "dirty" if prot == "clean" else "clean")).glob(f"{tag}__fold*.npz"))) == 5:
            out.append(np.mean([f1_score(y[np.load(f)["tst"]], np.load(f)["logits"].argmax(1), average="macro") for f in fs]))
    return np.mean(out), len(out)
if e12.exists():
    idx_ = pd.read_csv(RES / "tables" / "clean_benchmark_index.csv"); F_ = sorted(idx_.label.unique())
    yc_ = np.array([F_.index(l) for l in idx_.label]); yd_ = np.array(pickle.load(open(RES / "finetune_dirty" / "shared.pkl", "rb"))["y"])
    for m, r in pd.read_csv(e12, index_col=0).iterrows():
        if pd.isna(r.clean_macro_f1): continue
        if "fine-tuned" in m:
            t_ = m.replace(" (fine-tuned)", ""); (c_, nc), (d_, nd) = seed_mean("clean", t_, yc_), seed_mean("dirty", t_, yd_)
            print(m, "seeds", nc, nd); rows.append((NAME.get(m, m), d_, c_))
        else: rows.append((NAME.get(m, m), r.dirty_macro_f1, r.clean_macro_f1))
else:                                          # fall back to the fine-tuning checkpoints
    idx = pd.read_csv(RES / "tables" / "clean_benchmark_index.csv"); F = sorted(idx.label.unique())
    yc = np.array([F.index(l) for l in idx.label]); yd = np.array(pickle.load(open(RES / "finetune_dirty" / "shared.pkl", "rb"))["y"])
    def mf(sub, y, tag):
        v = []
        for fn in glob.glob(str(RES / sub / f"{tag}__fold*.npz")):
            z = np.load(fn); v.append(f1_score(y[z["tst"]], z["logits"].argmax(1), average="macro"))
        return np.mean(v)
    for tag in ["bert-base-uncased", "distilroberta-base"]:
        rows.append((NAME[f"{tag} (fine-tuned)"], mf("finetune_dirty", yd, tag), mf("finetune", yc, tag)))
D = pd.DataFrame(rows, columns=["model", "dirty", "clean"]); D["gain"] = D.dirty - D.clean
D = D.sort_values("gain").reset_index(drop=True)

fig, ax = plt.subplots(figsize=(3.45, 0.3 * len(D) + 0.8))
y = np.arange(len(D))
ax.hlines(y, D.clean, D.dirty, color="#b8b8b8", linewidth=2, zorder=1)
ax.scatter(D.clean, y, s=42, color=CLEAN, edgecolor="white", linewidth=1, zorder=3, label="de-duplicated")
ax.scatter(D.dirty, y, s=42, color=DIRTY, edgecolor="white", linewidth=1, zorder=3, label="duplicates kept")
for i, r in D.iterrows():
    ax.text(r.dirty + 0.012, i, f"+{100 * r.gain:.1f} pp", va="center", fontsize=6.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels(D.model, fontsize=7)
ax.set_xlim(0.58, 0.92); ax.set_ylim(-0.6, len(D) - 0.4); ax.set_xlabel("macro-F1 (5-fold CV)")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower center", ncol=2, handletextpad=0.3, columnspacing=1.5)
fig.tight_layout(rect=[0, 0.07, 1, 1]); fig.savefig(FIG / "E4_inflation.png", dpi=300); fig.savefig(FIG / "E4_inflation.pdf")
print("wrote E4_inflation with", len(D), "models")

# ---------- single-column replacements for the two wide figures (no full-width sections -> no page gaps) ----------
import json
SRC = ["kaggle", "livecareer", "resumeatlas", "inferenceprince", "synthetic_llm"]
SN = {"kaggle": "Kaggle-962", "livecareer": "LiveCareer", "resumeatlas": "ResumeAtlas", "inferenceprince": "InferencePrince", "synthetic_llm": "LLM-synthetic"}
S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated)
E0 = json.load(open(RES / "E0_audit.json")); A = E0["per_corpus"]
OV = pd.read_csv(RES / "tables" / "E0_overlap.csv", index_col=0).loc[SRC, SRC]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 4.3), gridspec_kw={"height_ratios": [1, 1.25]})
y = np.arange(len(SRC))[::-1]; h = 0.36
ex = np.array([A[s]["exact_dup_rate"] for s in SRC]) * 100; ne = np.array([A[s]["near_dup_within_rate"] for s in SRC]) * 100
a1.barh(y + h / 2, ex, h, color=S1, label="exact copies (% of records)", edgecolor="white", linewidth=1)
a1.barh(y - h / 2, ne, h, color=S2, label="near-duplicate (% of unique texts)", edgecolor="white", linewidth=1)
for yi, v in zip(y + h / 2, ex): a1.text(v + 1, yi, f"{v:.1f}", va="center", fontsize=6, color=INK)
for yi, v in zip(y - h / 2, ne): a1.text(v + 1, yi, f"{v:.1f}", va="center", fontsize=6, color=INK)
a1.set_yticks(y); a1.set_yticklabels([SN[s] for s in SRC], fontsize=7); a1.set_xlim(0, 95); a1.set_xlabel("%")
a1.grid(axis="x", color="#e6e6e6", linewidth=0.6); a1.set_axisbelow(True); a1.tick_params(axis="y", length=0)
a1.legend(frameon=False, fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.1)); a1.set_title("(a) Within-corpus duplication", fontsize=7.5, loc="left")
M = OV.values * 100; np.fill_diagonal(M, np.nan)
im = a2.imshow(M, cmap="Blues", vmin=0, vmax=100)
for i in range(len(SRC)):
    for j in range(len(SRC)):
        if i != j: a2.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 50 else INK)
a2.set_xticks(range(len(SRC))); a2.set_xticklabels([SN[s] for s in SRC], rotation=35, ha="right", fontsize=6.5)
a2.set_yticks(range(len(SRC))); a2.set_yticklabels([SN[s] for s in SRC], fontsize=6.5)
a2.set_xlabel("copy found in corpus", fontsize=7); a2.set_ylabel("résumés of corpus", fontsize=7)
for sp in a2.spines.values(): sp.set_visible(False)
a2.tick_params(length=0); cb = plt.colorbar(im, ax=a2, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
a2.set_title("(b) Cross-corpus overlap (%)", fontsize=7.5, loc="left")
fig.tight_layout(h_pad=1.2); fig.savefig(FIG / "E0_audit_col.png", dpi=300); fig.savefig(FIG / "E0_audit_col.pdf"); plt.close(fig)

idx = pd.read_csv(RES / "tables" / "clean_benchmark_index.csv")
vc = idx.groupby(["label", "source"]).size().unstack(fill_value=0)[["resumeatlas", "livecareer", "kaggle"]]
vc = vc.loc[vc.sum(1).sort_values().index]
fig, ax = plt.subplots(figsize=(3.45, 4.4)); left = np.zeros(len(vc)); yy = np.arange(len(vc))
for s, c in zip(["resumeatlas", "livecareer", "kaggle"], [S1, S2, S3]):
    ax.barh(yy, vc[s], left=left, color=c, label=SN[s], height=0.78, edgecolor="white", linewidth=0.6); left += vc[s].values
ax.set_yticks(yy); ax.set_yticklabels(vc.index, fontsize=5); ax.set_ylim(-0.6, len(vc) - 0.4)
ax.set_xlabel("unique résumés", fontsize=7); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=6.5)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "benchmark_distribution_col.png", dpi=300); fig.savefig(FIG / "benchmark_distribution_col.pdf"); plt.close(fig)
print("wrote single-column audit and benchmark figures")

# ---------- per-field F1 (single column, neutral labels) ----------
PC = pd.read_csv(RES / "tables" / "E8_per_class_f1.csv")
cols = [("kNN (tuned)", "k-NN (tuned)", S3), ("Linear SVM", "Linear SVM", S2), ("bert-base-uncased (fine-tuned)", "BERT-base (fine-tuned)", S1)]
PC = PC.sort_values("bert-base-uncased (fine-tuned)").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.45, 4.4)); yy = np.arange(len(PC))
for c, lab, col in cols:
    ax.scatter(PC[c], yy, s=11, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.4)
ax.set_yticks(yy); ax.set_yticklabels(PC.field, fontsize=4.6); ax.set_ylim(-0.7, len(PC) - 0.3); ax.set_xlim(-0.02, 1.02)
ax.set_xlabel("F1 (out-of-fold)", fontsize=7); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=6.5)
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6); ax.grid(axis="y", color="#f2f2f2", linewidth=0.4); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.8), handletextpad=0.2)
fig.tight_layout(); fig.savefig(FIG / "E8_per_class_col.png", dpi=300); fig.savefig(FIG / "E8_per_class_col.pdf"); plt.close(fig)
print("wrote per-class figure")
