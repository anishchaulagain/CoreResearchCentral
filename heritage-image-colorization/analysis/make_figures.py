"""Figures for the TINGE paper, built only from measured outputs.
usage: python make_figures.py   (from this folder)"""
import os, json, csv, numpy as np, cv2, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); D = f"{HERE}/../results/eval_results"; F = f"{HERE}/figures"; os.makedirs(F, exist_ok=True)
SYNC = f"{HERE}/../results/kaggle_sync"; KIT = f"{HERE}/../kit"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "mathtext.fontset": "stix"})
z = np.load(f"{D}/heritage_preds.npz", allow_pickle=True)
files = [str(f) for f in z["files"]]
u8 = lambda a: (np.clip(a, 0, 1) * 255).round().astype(np.uint8)     # 8-bit copies: 4x less memory, same PNG output
GT = u8(z["gt"])
M = {k: u8(z[m]) for k, m in [("gray", "m0"), ("zhang", "m1"), ("orig", "m2"), ("land", "m3"), ("ours", "m6")]}
del z
SHORT = {"Ashok_stupa_Chaitya": "Ashok Stupa", "Bhagwati_Temple": "Bhagwati T.", "Ganesh_Mandir_Patan": "Ganesh Mandir",
         "Hiranya_Varna_Mahavihar_Golden_Temple": "Golden Temple", "Shiva_Panchayatan_Temple": "Shiva Panch.", "Sujat_Prabha_Maha_Bihar": "Sujat Prabha"}

# ---------- Fig. 1: framework ----------
def box(ax, x, y, w, h, t, fc="#fff", ls="-", fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc=fc, ec="#222", lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.12)
def arr(ax, p, q, c="#222", ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=c, ls=ls, connectionstyle=cs))
fig, ax = plt.subplots(figsize=(3.5, 3.25), dpi=400); ax.set_xlim(0, 10.4); ax.set_ylim(0, 9.6); ax.axis("off")
for y0, h, c, ec, t in [(6.55, 2.95, "#eef3fb", "#5b7db1", "Phase A: general colour prior (landscapes, 5,833 images)"),
                        (3.35, 2.95, "#fbf1ea", "#b9774b", "Phase B: heritage transfer (20 training sites, 697 photos)"),
                        (0.05, 3.05, "#eef7ec", "#4f8a4b", "Inference on unseen heritage sites")]:
    ax.add_patch(FancyBboxPatch((0.05, y0), 10.3, h, boxstyle="round,pad=0,rounding_size=0.15", fc=c, ec=ec, lw=0.8))
    ax.text(0.25, y0 + h - 0.38, t, fontsize=6.9, fontweight="bold", color=ec)
box(ax, 0.25, 6.75, 2.6, 1.7, "A1: L1\npre-training\n15 epochs\n(ImageNet init.)")
box(ax, 3.35, 6.75, 3.1, 1.7, "A2: cGAN training\n75 epochs\n$\\mathcal{L}_{cGAN}+100\\,\\mathcal{L}_{L1}$")
box(ax, 6.95, 6.75, 3.2, 1.7, "Landscape model\n(general prior)", fc="#dde3ee")
arr(ax, (2.85, 7.6), (3.35, 7.6)); arr(ax, (6.45, 7.6), (6.95, 7.6))
box(ax, 0.25, 3.55, 2.6, 1.7, "B1: L1 fine-tune\n10 epochs, from\nlandscape model")
box(ax, 3.35, 3.55, 3.1, 1.7, "B2: cGAN fine-tuning\n15 epochs\n(D initialised from A2)")
box(ax, 6.95, 3.55, 3.2, 1.7, "Heritage model\n(proposed)", fc="#fde9c9")
arr(ax, (2.85, 4.4), (3.35, 4.4)); arr(ax, (6.45, 4.4), (6.95, 4.4))
box(ax, 0.25, 0.35, 2.0, 1.75, "Grayscale\nphoto\n$\\rightarrow$ L channel", fc="#e6e6e6")
box(ax, 2.75, 0.35, 3.0, 1.75, "U-Net generator\nResNet-34 encoder,\nskip connections\n$\\rightarrow$ (a, b)")
box(ax, 6.25, 0.35, 1.7, 1.75, "Lab\n$\\rightarrow$ RGB", fc="#fff")
box(ax, 8.45, 0.35, 1.7, 1.75, "Colour\nphoto", fc="#fde9c9")
arr(ax, (2.25, 1.22), (2.75, 1.22)); arr(ax, (5.75, 1.22), (6.25, 1.22)); arr(ax, (7.95, 1.22), (8.45, 1.22))
arr(ax, (8.55, 3.55), (4.25, 2.1), c="#8a4d22", ls=":", cs="arc3,rad=-0.1")
fig.savefig(f"{F}/fig1_framework.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Fig. 2: real training dynamics ----------
orig = list(csv.DictReader(open(f"{HERE}/../results/real_training_log.csv")))
h = json.load(open(f"{SYNC}/history.json"))
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.65), dpi=400)
ax = axs[0]; e = [int(r["epoch"]) + 1 for r in orig]
ax.plot(e, [float(r["d_loss"]) for r in orig], color="#2c4f86", lw=1, label="D loss (BCE)")
ax.axhline(np.log(2), color="#2c4f86", ls=":", lw=0.7); ax.text(74, 0.697, "ln 2", fontsize=5.5, ha="right", va="bottom", color="#2c4f86")
ax.set_ylim(0.6, 0.8); ax.set_xlabel("Epoch"); ax.set_ylabel("D loss", color="#2c4f86"); ax.set_title("(a) Earlier cGAN", fontsize=7)
ax2 = ax.twinx(); ax2.plot(e, [float(r["g_loss"]) for r in orig], color="#c0392b", lw=1); ax2.set_yscale("log")
ax2.set_ylabel("G loss (log)", color="#c0392b", fontsize=7); ax2.tick_params(labelsize=6); ax.tick_params(labelsize=6)
ax = axs[1]
seq = [("A2", h["A2"]), ("B2", h["B2"])]; x0 = 0
for name, recs in seq:
    ep = np.arange(x0 + 1, x0 + len(recs) + 1)
    ax.plot(ep, [r["d_real"] for r in recs], color="#4f8a4b", lw=1, label="D(real)" if name == "A2" else None)
    ax.plot(ep, [r["d_fake"] for r in recs], color="#c0392b", lw=1, label="D(fake)" if name == "A2" else None)
    x0 += len(recs)
ax.axvline(75.5, color="#777", ls="--", lw=0.6); ax.text(37, 0.62, "landscape cGAN", fontsize=5.5, ha="center"); ax.text(83, 0.62, "heritage", fontsize=5.5, ha="center")
ax.axhline(0.5, color="#999", ls=":", lw=0.6); ax.set_ylim(0.35, 0.65); ax.set_xlabel("Adversarial epoch"); ax.set_title("(b) Proposed model", fontsize=7)
ax.legend(fontsize=5.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="center", bbox_to_anchor=(0.42, 0.49), ncol=2); ax.tick_params(labelsize=6)
plt.tight_layout(w_pad=0.6); fig.savefig(f"{F}/fig2_training.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Fig. 3: qualitative, one image per held-out site ----------
rng = np.random.default_rng(42)
sites = sorted(SHORT)
pick = [int(rng.choice([i for i, f in enumerate(files) if f.startswith(s + "/")])) for s in sites]
cols = [("Input", "gray"), ("Zhang et al.", "zhang"), ("Earlier cGAN", "orig"), ("Landscape", "land"), ("Ours", "ours"), ("Ground truth", None)]
def grid(idx, path, labels=None):
    fig, ax = plt.subplots(len(idx), len(cols), figsize=(3.5, 0.62 * len(idx) + 0.18), dpi=400, squeeze=False)
    for r, i in enumerate(idx):
        for c, (t, k) in enumerate(cols):
            ax[r, c].imshow(GT[i] if k is None else M[k][i]); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values(): s.set_visible(False)
            if r == 0: ax[r, c].set_title(t, fontsize=5.6)
        if labels: ax[r, 0].set_ylabel(labels[r], fontsize=5.5)
    plt.subplots_adjust(wspace=0.03, hspace=0.04); fig.savefig(path, bbox_inches="tight", pad_inches=0.01); plt.close(fig)
grid(pick, f"{F}/fig3_qualitative.png", [SHORT[s] for s in sites])
# ---------- Fig. 4: failure cases (lowest PSNR of the proposed model) ----------
df = pd.read_csv(f"{D}/heritage_test_per_image.csv")
ours = df[df.method == "Ours: landscape→heritage (full)"].sort_values("PSNR")
worst = []
for f in ours.file:
    i = files.index(f)
    if all(np.abs(GT[i].astype(np.int16) - GT[j]).mean() / 255 > 0.12 for j in worst): worst.append(i)   # skip near-duplicates
    if len(worst) == 3: break
grid(worst, f"{F}/fig4_failures.png", [SHORT[files[i].split("/")[0]] for i in worst])

# ---------- Fig. 5: per-site LPIPS ----------
ps = pd.read_csv(f"{D}/heritage_test_per_site.csv")
show = [("Zhang et al. [ECCV16]", "Zhang et al.", "#9aa5b1"), ("Original model (RGB, MSE-dominated)", "Earlier cGAN", "#c9a27e"),
        ("Landscape cGAN U-Net", "Landscape", "#7da4d6"), ("Ours: landscape→heritage (full)", "Ours", "#c0392b")]
fig, ax = plt.subplots(figsize=(3.5, 1.75), dpi=400); w = 0.2; x = np.arange(len(sites))
for k, (m, lab, c) in enumerate(show):
    v = [float(ps[(ps.site == s) & (ps.method == m)]["LPIPS"].iloc[0]) for s in sites]
    ax.bar(x + (k - 1.5) * w, v, w, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels([SHORT[s] for s in sites], fontsize=5.8, rotation=20); ax.set_ylabel("LPIPS (lower is better)")
ax.legend(fontsize=5.5, frameon=False, ncol=4, loc="upper left"); ax.set_ylim(0, 0.33); ax.grid(axis="y", alpha=0.3, lw=0.4)
fig.savefig(f"{F}/fig5_per_site.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Fig. 6: fidelity vs vividness ----------
summ = df.groupby("method", sort=False)[["LPIPS", "Colorfulness"]].mean()
lab = {"Grayscale input": "Grayscale", "Zhang et al. [ECCV16]": "Zhang et al.", "Original model (RGB, MSE-dominated)": "Earlier cGAN",
       "Landscape cGAN U-Net": "Landscape", "Heritage-only cGAN U-Net": "Heritage-only", "Ours: landscape→heritage, L1 stage only": "Ours (L1 only)",
       "Ours: landscape→heritage (full)": "Ours (full)"}
fig, ax = plt.subplots(figsize=(3.5, 1.9), dpi=400)
for m, r in summ.iterrows():
    c = "#c0392b" if m.startswith("Ours") else "#2c4f86"
    ax.scatter(r.Colorfulness, r.LPIPS, s=14, color=c, zorder=3)
    ax.annotate(lab[m], (r.Colorfulness, r.LPIPS), xytext=(3, 3), textcoords="offset points", fontsize=5.8)
ax.axvline(38.34, color="#4f8a4b", ls="--", lw=0.7); ax.text(38.0, 0.198, "real photos", fontsize=5.8, color="#4f8a4b", ha="right")
ax.set_xlabel("Colourfulness (Hasler and Süsstrunk)"); ax.set_ylabel("LPIPS (lower is better)"); ax.set_xlim(-2, 47); ax.grid(alpha=0.25, lw=0.4)
fig.savefig(f"{F}/fig6_tradeoff.png", bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ---------- Fig. 7: genuinely monochrome photographs (no ground truth) ----------
import onnxruntime as ort
sess = ort.InferenceSession(f"{HERE}/../onnx_model/colormender_heritage.onnx", providers=["CPUExecutionProvider"])
net = cv2.dnn.readNetFromCaffe(f"{KIT}/colorization_deploy_v2.prototxt", f"{KIT}/colorization_release_v2.caffemodel")
pts = np.load(f"{KIT}/pts_in_hull.npy").transpose().reshape(2, 313, 1, 1)
net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype("float32")]
net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, dtype="float32")]
toL = lambda g: cv2.cvtColor(np.repeat(g[..., None], 3, 2), cv2.COLOR_RGB2LAB)[..., :1]
def ours_full(g):
    s = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
    ab = sess.run(None, {"L_norm": (toL(s) / 50 - 1).transpose(2, 0, 1)[None].astype(np.float32)})[0][0].transpose(1, 2, 0) * 110
    return np.clip(cv2.cvtColor(np.concatenate([toL(g), cv2.resize(ab, g.shape[::-1])], 2).astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
def zhang_full(g):
    lab = cv2.cvtColor(np.repeat(g[..., None], 3, 2).astype(np.float32), cv2.COLOR_RGB2LAB)
    net.setInput(cv2.dnn.blobFromImage(cv2.resize(lab, (224, 224))[:, :, 0] - 50))
    ab = cv2.resize(net.forward()[0].transpose(1, 2, 0), g.shape[::-1])
    return np.clip(cv2.cvtColor(np.concatenate([lab[:, :, :1], ab], 2), cv2.COLOR_LAB2RGB), 0, 1)
photos = [f"{KIT}/nepal/{n}.jpg" for n in ("7129", "7130", "7132")]
fig, ax = plt.subplots(len(photos), 3, figsize=(3.5, 1.55 * len(photos)), dpi=400, squeeze=False)
for r, p in enumerate(photos):
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = cv2.resize(g, (480, int(480 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
    for c, (t, im) in enumerate([("Monochrome input", np.repeat(g[..., None], 3, 2)), ("Zhang et al.", zhang_full(g)), ("Ours", ours_full(g))]):
        ax[r, c].imshow(im); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(t, fontsize=6.5)
plt.subplots_adjust(wspace=0.03, hspace=0.04); fig.savefig(f"{F}/fig7_monochrome.png", bbox_inches="tight", pad_inches=0.01); plt.close(fig)
print("figures:", sorted(os.listdir(F)), "| failure files:", [files[i] for i in worst])
