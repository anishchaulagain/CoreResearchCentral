"""Figures for the college-journal paper. Usage: python make_figs.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(sys.argv[1]); FIG = Path(__file__).with_name("figures"); FIG.mkdir(exist_ok=True)
S1, S2, S3 = "#257de0", "#f47230", "#00b894"      # validated categorical slots (light surface)
INK, MUTED = "#222222", "#6b6b6b"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})

# ---- accuracy on copied vs unseen test résumés (original split) and under de-duplicated CV ----
R = pd.read_csv(RES / "protocol_comparison.csv")
P1 = R[R.protocol.str.startswith("P1")].set_index("model"); P3 = R[R.protocol.str.startswith("P3")].set_index("model")
order = list(P3.sort_values("accuracy").index)
SHORT = {"k-NN (original, k=5, Euclidean)": "k-NN (original)", "k-NN (cosine, tuned k)": "k-NN (cosine, tuned)",
         "Multinomial naive Bayes": "Naive Bayes", "Logistic regression": "Logistic regression", "Linear SVM": "Linear SVM"}
fig, ax = plt.subplots(figsize=(3.45, 2.9)); y = np.arange(len(order)); h = 0.26
for off, vals, col, lab in [(h, P1.loc[order, "acc_copied"], S2, "test résumés copied in training"),
                            (0, P1.loc[order, "acc_unseen"], S1, "unseen test résumés"),
                            (-h, P3.loc[order, "accuracy"], S3, "de-duplicated 5-fold CV")]:
    ax.barh(y + off, vals * 100, h, color=col, label=lab, edgecolor="white", linewidth=0.8)
    for yi, v in zip(y + off, vals): ax.text(v * 100 + 1, yi, f"{v * 100:.0f}", va="center", fontsize=5.8, color=INK)
ax.set_yticks(y); ax.set_yticklabels([SHORT[m] for m in order], fontsize=7); ax.set_xlim(0, 112); ax.set_xlabel("accuracy (%)")
ax.grid(axis="x", color="#e6e6e6", linewidth=0.6); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6, loc="lower center", ncol=2, columnspacing=1.0, handletextpad=0.4)
fig.tight_layout(rect=[0, 0.11, 1, 1]); fig.savefig(FIG / "copied_vs_unseen.png", dpi=300); plt.close(fig)

# ---- k sweep under both protocols ----
K = pd.read_csv(RES / "k_sweep.csv")
fig, ax = plt.subplots(figsize=(3.3, 2.2))
ax.plot(K.k, K.P1_accuracy * 100, "-o", color=S2, ms=4, lw=1.6, label="original split (duplicates kept)")
ax.plot(K.k, K.P3_accuracy * 100, "-o", color=S1, ms=4, lw=1.6, label="de-duplicated 5-fold CV")
for col, src in [(S2, "P1_accuracy"), (S1, "P3_accuracy")]:
    i = K[src].idxmax(); ax.annotate(f"best k={int(K.k[i])}", (K.k[i], K[src][i] * 100), textcoords="offset points", xytext=(4, 6), fontsize=6, color=INK)
ax.set_xscale("log"); ax.set_xticks(K.k); ax.set_xticklabels(K.k); ax.minorticks_off()
ax.set_xlabel("k (neighbours)"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(48, 92)
ax.grid(color="#eeeeee", linewidth=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "k_sweep.png", dpi=300); plt.close(fig)
print("figures written")

# ---- per-field F1: linear SVM vs original k-NN (de-duplicated CV), grouped by source ----
PF = pd.read_csv(RES / "per_field_f1.csv").sort_values(["source", "f1_best"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(3.45, 4.3)); yy = np.arange(len(PF))
ax.hlines(yy, PF[["f1_best", "f1_original_knn"]].min(1), PF[["f1_best", "f1_original_knn"]].max(1), color="#cccccc", lw=1.2, zorder=1)
ax.scatter(PF.f1_original_knn, yy, s=14, color=S2, label="k-NN (original)", zorder=3, edgecolor="white", linewidth=0.4)
ax.scatter(PF.f1_best, yy, s=14, color=S1, label="Linear SVM", zorder=3, edgecolor="white", linewidth=0.4)
ax.set_yticks(yy); ax.set_yticklabels(PF.field, fontsize=5.2)
n_k = int((PF.source == "Kaggle").sum()); ax.axhline(n_k - 0.5, color=MUTED, lw=0.6, ls="--")
ax.text(0.5, n_k - 0.9, "Kaggle fields ↓", fontsize=5.5, color=MUTED, va="top"); ax.text(0.5, n_k - 0.1, "LiveCareer fields ↑", fontsize=5.5, color=MUTED, va="bottom")
ax.set_xlim(0, 1.02); ax.set_ylim(-0.7, len(PF) - 0.3); ax.set_xlabel("F1 (de-duplicated 5-fold CV)", fontsize=7)
ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "per_field.png", dpi=300); plt.close(fig)

# ---- learning curve (de-duplicated CV) ----
LC = pd.read_csv(RES / "x5_learning_curve.csv")
fig, ax = plt.subplots(figsize=(3.2, 2.0))
for name, col in [("Linear SVM", S1), ("k-NN (original)", S2)]:
    g = LC[LC.model == name]; ax.plot(g.n_train, g.accuracy * 100, "-o", color=col, ms=4, lw=1.6, label=name)
ax.set_xlabel("training résumés per fold"); ax.set_ylabel("accuracy (%)"); ax.grid(color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(FIG / "learning_curve.png", dpi=300); plt.close(fig)
print("extra figures written")
