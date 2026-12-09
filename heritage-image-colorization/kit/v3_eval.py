"""Final evaluation for the heritage paper. Outputs -> /kaggle/working/v3eval (summary csv/json, per-image, figures)."""
import os, glob, json, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn
from skimage.color import rgb2lab, deltaE_ciede2000
from scipy.stats import wilcoxon
SIZE = 128; SEED = 42; OUT = "/kaggle/working/v3eval"; os.makedirs(OUT, exist_ok=True)
HN = "/kaggle/working/heritagenet"; V3 = "/kaggle/working/v3"; dev = torch.device("cuda:0")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); open(f"{OUT}/eval.log", "a").write(s + "\n")
src = open("/kaggle/working/v3_train.py").read()
exec(src[src.index("class Up(nn.Module):"):src.index("def patch_disc")])
sp = json.load(open(f"{V3}/split.json"))

def center_square(img):
    h, w = img.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]
def her_pair(f):
    bgr = cv2.resize(center_square(cv2.imread(os.path.join(HN, f))), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
def _find_color_dir():
    d = [x for x in glob.glob("/kaggle/input/**/color", recursive=True) if os.path.isdir(x) and len(os.listdir(x)) > 5000]
    if d: return d[0]
    import kagglehub
    root = kagglehub.dataset_download("theblackmamba31/landscape-image-colorization")
    return [x for x in glob.glob(f"{root}/**/color", recursive=True) if os.path.isdir(x)][0]
color_dir = _find_color_dir()
def land_pair(f):
    bgr = cv2.imread(os.path.join(color_dir, f))
    return (cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE)).astype(np.float32) / 255,
            cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (SIZE, SIZE)).astype(np.float32) / 255)

def unet_predict(G, grays):
    Ls = np.stack([cv2.cvtColor(np.repeat(g[..., None], 3, 2), cv2.COLOR_RGB2LAB)[..., :1] for g in grays])
    out = []
    with torch.no_grad():
        for s in range(0, len(Ls), 64):
            t = torch.from_numpy(Ls[s:s + 64]).permute(0, 3, 1, 2).float().to(dev) / 50 - 1
            out.append(G(t).permute(0, 2, 3, 1).cpu().numpy() * 110)
    ab = np.concatenate(out)
    return np.stack([np.clip(cv2.cvtColor(np.concatenate([L, a], 2).astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1) for L, a in zip(Ls, ab)])
net = cv2.dnn.readNetFromCaffe("/kaggle/working/cm/colorization_deploy_v2.prototxt", "/kaggle/working/cm/colorization_release_v2.caffemodel")
pts = np.load("/kaggle/working/cm/pts_in_hull.npy").transpose().reshape(2, 313, 1, 1)
net.getLayer(net.getLayerId("class8_ab")).blobs = [pts.astype("float32")]
net.getLayer(net.getLayerId("conv8_313_rh")).blobs = [np.full([1, 313], 2.606, dtype="float32")]
def zhang(g):
    lab = cv2.cvtColor(np.repeat(g[..., None], 3, 2).astype(np.float32), cv2.COLOR_RGB2LAB)
    net.setInput(cv2.dnn.blobFromImage(cv2.resize(lab, (224, 224))[:, :, 0] - 50))
    ab = cv2.resize(net.forward()[0].transpose(1, 2, 0), (g.shape[1], g.shape[0]))
    return np.clip(cv2.cvtColor(np.concatenate([lab[:, :, :1], ab], 2), cv2.COLOR_LAB2RGB), 0, 1)
def loadG(name):
    G = ResUNet(pretrained=False).to(dev).eval(); G.load_state_dict(torch.load(f"{V3}/{name}", map_location=dev)); return G
MODELS = {"Landscape cGAN U-Net": "G_landscape.pt", "Heritage-only cGAN U-Net": "G_heritage_only.pt",
          "Ours: landscape→heritage, L1 stage only": "G_B1_end.pt", "Ours: landscape→heritage (full)": "G_heritage_ft.pt"}
MODELS = {k: v for k, v in MODELS.items() if os.path.exists(f"{V3}/{v}")}
GS = {k: loadG(v) for k, v in MODELS.items()}
MAIN = "Ours: landscape→heritage (full)"

def colorfulness(im):
    r, g, b = [im[..., i] * 255 for i in range(3)]; rg, yb = r - g, 0.5 * (r + g) - b
    return np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
import lpips
lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
tt = lambda a: torch.from_numpy(a.transpose(0, 3, 1, 2) * 2 - 1).float().to(dev)

def evaluate(tag, files, pairfn, orig_npy, sites=None):
    GT, X = map(np.stack, zip(*[pairfn(f) for f in files]))
    keep = np.percentile((GT.max(3) - GT.min(3)).reshape(len(GT), -1), 99, axis=1) >= 3 / 255   # drop grayscale "ground truth"
    t = {}
    P = {"Grayscale input": np.repeat(X[..., None], 3, 3)}
    t0 = time.time(); P["Zhang et al. [ECCV16]"] = np.stack([zhang(g) for g in X]); t["zhang_ms_cpu"] = 1000 * (time.time() - t0) / len(X)
    P["Original model (RGB, MSE-dominated)"] = np.load(orig_npy)
    for k, G in GS.items():
        unet_predict(G, X[:32]); torch.cuda.synchronize(); t0 = time.time()
        P[k] = unet_predict(G, X); torch.cuda.synchronize(); t[f"{k} ms_gpu"] = 1000 * (time.time() - t0) / len(X)
    rows = []
    for name, A in P.items():
        lpv = np.concatenate([lp(tt(A[s:s + 64]), tt(GT[s:s + 64])).flatten().detach().cpu().numpy() for s in range(0, len(GT), 64)])
        for i in np.where(keep)[0]:
            p, g = A[i].astype(np.float64), GT[i].astype(np.float64)
            rows.append({"method": name, "file": files[i], "site": files[i].split("/")[0] if sites else "",
                         "PSNR": psnr_fn(g, p, data_range=1.0), "SSIM": ssim_fn(g, p, data_range=1.0, channel_axis=2),
                         "LPIPS": float(lpv[i]), "DeltaE2000": deltaE_ciede2000(rgb2lab(g), rgb2lab(p)).mean(),
                         "MAE": np.abs(p - g).mean(), "Colorfulness": colorfulness(p)})
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/{tag}_per_image.csv", index=False)
    metrics = ["PSNR", "SSIM", "LPIPS", "DeltaE2000", "MAE", "Colorfulness"]
    summ = df.groupby("method", sort=False)[metrics].agg(["mean", "std"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(f"{OUT}/{tag}_summary.csv")
    tests = {}
    if MAIN in P:
        a = df[df.method == MAIN].reset_index(drop=True)
        for ref in [n for n in P if n != MAIN]:
            b = df[df.method == ref].reset_index(drop=True)
            for m in metrics: tests[f"{ref} | {m}"] = {"median_diff_main_minus_ref": float(np.median(a[m] - b[m])), "p": float(wilcoxon(a[m], b[m]).pvalue)}
    rep = {"n_images": int(keep.sum()), "n_removed_grayscale_gt": int((~keep).sum()),
           "gt_colorfulness": float(np.mean([colorfulness(GT[i]) for i in np.where(keep)[0]])), "timing": t,
           "wilcoxon": tests, "summary": json.loads(summ.to_json(orient="index"))}
    if sites:
        ps = df.groupby(["site", "method"], sort=False)[["PSNR", "SSIM", "LPIPS", "DeltaE2000", "Colorfulness"]].mean().round(4)
        ps.to_csv(f"{OUT}/{tag}_per_site.csv")
    json.dump(rep, open(f"{OUT}/{tag}_report.json", "w"), indent=2)
    pd.set_option("display.width", 250); log(f"\n=== {tag}: {int(keep.sum())} images ===\n" + summ.round(4).to_string())
    return GT, X, P, df

GTh, Xh, Ph, dfh = evaluate("heritage_test", sp["heritage_test"], her_pair, f"{OUT}/orig_heritage_test.npy", sites=True)
evaluate("landscape_test", sp["landscape_test"], land_pair, f"{OUT}/orig_landscape_test.npy")

# ---------------- figures ----------------
cols = ["Input", "Zhang et al.", "Original model", "Landscape model", "Ours", "Ground truth"]
keys = ["Grayscale input", "Zhang et al. [ECCV16]", "Original model (RGB, MSE-dominated)", "Landscape cGAN U-Net", MAIN]
def grid(idx, fname, gt=True):
    nc = len(cols) if gt else len(cols) - 1
    fig, ax = plt.subplots(len(idx), nc, figsize=(2 * nc, 2 * len(idx)), dpi=200, squeeze=False)
    for r, i in enumerate(idx):
        ims = [Ph[k][i] for k in keys] + ([GTh[i]] if gt else [])
        for c, im in enumerate(ims):
            ax[r, c].imshow(im); ax[r, c].axis("off")
            if r == 0: ax[r, c].set_title(cols[c], fontsize=10)
    plt.tight_layout(); plt.savefig(f"{OUT}/{fname}", bbox_inches="tight"); plt.close()
rng = np.random.default_rng(SEED); files = sp["heritage_test"]
one_per_site = [int(rng.choice([i for i, f in enumerate(files) if f.startswith(s + "/")])) for s in sp["heritage_test_sites"]]
grid(one_per_site, "heritage_one_per_site.png")
m = dfh[dfh.method == MAIN].set_index("file")["PSNR"]
worst = [files.index(f) for f in m.sort_values().index[:3]]
grid(worst, "heritage_worst3.png")
nep = sorted(glob.glob("/kaggle/working/cm/nepal/*.jpg"))
Gn = np.stack([cv2.cvtColor(cv2.resize(center_square(cv2.imread(p)), (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for p in nep])
Cn = np.stack([cv2.cvtColor(cv2.resize(center_square(cv2.imread(p)), (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 for p in nep])
Pn = {"Grayscale input": np.repeat(Gn[..., None], 3, 3), "Zhang et al. [ECCV16]": np.stack([zhang(g) for g in Gn]),
      "Original model (RGB, MSE-dominated)": np.load(f"{OUT}/orig_nepal.npy")}
for k in ("Landscape cGAN U-Net", MAIN):
    if k in GS: Pn[k] = unet_predict(GS[k], Gn)
fig, ax = plt.subplots(len(nep), 6, figsize=(12, 2 * len(nep)), dpi=200)
for r in range(len(nep)):
    for c, im in enumerate([Pn[k][r] for k in keys] + [Cn[r]]):
        ax[r, c].imshow(im); ax[r, c].axis("off")
        if r == 0: ax[r, c].set_title(cols[c], fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/nepal_photos.png", bbox_inches="tight"); plt.close()
np.savez_compressed(f"{OUT}/heritage_preds.npz", files=np.array(files), gt=GTh, gray=Xh, **{f"m{i}": Ph[k] for i, k in enumerate(Ph)},
                    names=np.array(list(Ph)))
import zipfile
with zipfile.ZipFile(f"{OUT}/v3eval_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(OUT):
        if not f.endswith(".zip") and not f.endswith(".npy"): z.write(os.path.join(OUT, f), f)
log("EVAL DONE")
