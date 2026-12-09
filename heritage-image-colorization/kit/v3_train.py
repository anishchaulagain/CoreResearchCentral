"""ColorMender v3: cGAN + U-Net colorization of Nepali heritage monuments.
Phases (resumable; a checkpoint is written after every epoch):
  A1 landscape L1 pre-training      A2 landscape cGAN            -> G_landscape.pt
  B1 heritage L1 fine-tuning        B2 heritage cGAN fine-tuning -> G_heritage_ft.pt   (main model)
  C1 heritage-only L1 (no landscape) C2 heritage-only cGAN       -> G_heritage_only.pt (ablation)
Held-out: 6 heritage sites (chosen at random, seed 42) + the 996 landscape test images."""
import os, glob, json, time, random, sys
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision

SEED = 42; SIZE = 128; BS = 32; LAMBDA = 100.0
PHASES = [("A1", 15), ("A2", 75), ("B1", 10), ("B2", 15), ("C1", 10), ("C2", 15)]
OUT = "/kaggle/working/v3"; CACHE = f"{OUT}/cache"; os.makedirs(CACHE, exist_ok=True)
HN = "/kaggle/working/heritagenet"
dev = torch.device("cuda:0")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); open(f"{OUT}/train.log", "a").write(s + "\n")
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
seed_all(SEED)

# ---------------- datasets (auto-download in a fresh session) ----------------
if not os.path.isdir(HN) or len(os.listdir(HN)) < 20:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id="delta275/HeritageNet", repo_type="dataset", local_dir=HN, max_workers=16)
def find_color_dir():
    d = [x for x in glob.glob("/kaggle/input/**/color", recursive=True) if os.path.isdir(x) and len(os.listdir(x)) > 5000]
    if d: return d[0]
    import kagglehub
    root = kagglehub.dataset_download("theblackmamba31/landscape-image-colorization")
    return [x for x in glob.glob(f"{root}/**/color", recursive=True) if os.path.isdir(x)][0]

# ---------------- splits ----------------
sites = sorted(d for d in os.listdir(HN) if os.path.isdir(os.path.join(HN, d)) and not d.startswith("."))
named = [s for s in sites if not s.startswith("Heritage_")]            # placeholder-named sites always stay in training
test_sites = sorted(random.Random(SEED).sample(named, 6))
train_sites = [s for s in sites if s not in test_sites]
def site_files(ss):
    return sorted(os.path.join(s, f) for s in ss for f in os.listdir(os.path.join(HN, s)) if f.lower().endswith((".jpg", ".jpeg", ".png")))
h_train_all = site_files(train_sites); random.Random(SEED).shuffle(h_train_all)
n_val = max(30, len(h_train_all) // 10)
h_val, h_train = sorted(h_train_all[:n_val]), sorted(h_train_all[n_val:])
h_test = site_files(test_sites)
color_dir = find_color_dir()
held_land = set(json.load(open("/kaggle/working/results/eval_file_list.json")))
l_pool = sorted(f for f in os.listdir(color_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")) and f not in held_land)
random.Random(SEED).shuffle(l_pool)
l_val, l_train = l_pool[:300], l_pool[300:]
split = {"heritage_test_sites": test_sites, "heritage_train_sites": train_sites, "heritage_train": h_train,
         "heritage_val": h_val, "heritage_test": h_test, "landscape_train": l_train, "landscape_val": l_val,
         "landscape_test": sorted(held_land)}
json.dump(split, open(f"{OUT}/split.json", "w"), indent=1)
log(f"heritage: train {len(h_train)} / val {len(h_val)} / test {len(h_test)} (test sites: {test_sites})")
log(f"landscape: train {len(l_train)} / val {len(l_val)} / test {len(held_land)} (excluded)")

# ---------------- data ----------------
def lab_pair(rgb_u8, gray_u8):
    rgb = rgb_u8.astype(np.float32) / 255; g = gray_u8.astype(np.float32) / 255
    L = cv2.cvtColor(np.repeat(g[..., None], 3, 2), cv2.COLOR_RGB2LAB)[..., :1]
    ab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1:]
    return np.concatenate([L / 50 - 1, ab / 110], 2).astype(np.float32)
def center_square(img):
    h, w = img.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return img[y:y + s, x:x + s]
def load_landscape(fs, size):
    out = []
    for f in fs:
        bgr = cv2.imread(os.path.join(color_dir, f))
        out.append(lab_pair(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (size, size)),
                            cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (size, size))))
    return np.stack(out)
def load_heritage(fs, short):
    """keeps aspect: short side resized to `short` (train) — returns list of Lab arrays"""
    out = []
    for f in fs:
        bgr = cv2.imread(os.path.join(HN, f)); h, w = bgr.shape[:2]; s = short / min(h, w)
        bgr = cv2.resize(bgr, (max(short, round(w * s)), max(short, round(h * s))), interpolation=cv2.INTER_AREA)
        out.append(lab_pair(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    return out
def load_heritage_eval(fs):
    out = []
    for f in fs:
        bgr = center_square(cv2.imread(os.path.join(HN, f)))
        bgr = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out.append(lab_pair(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    return np.stack(out)
def cached(name, fn):
    p = f"{CACHE}/{name}.npy"
    if os.path.exists(p): return np.load(p, allow_pickle=True)
    t0 = time.time(); a = fn()
    if isinstance(a, list):                                  # ragged list -> 1-D object array (never a 4-D object array)
        o = np.empty(len(a), dtype=object)
        for i, x in enumerate(a): o[i] = x
        a = o
    np.save(p, a, allow_pickle=True)
    log(f"cached {name} in {time.time() - t0:.0f}s"); return np.load(p, allow_pickle=True)
LTR = torch.from_numpy(cached("land_train", lambda: load_landscape(l_train, 144))).permute(0, 3, 1, 2)
LVA = torch.from_numpy(cached("land_val", lambda: load_landscape(l_val, SIZE))).permute(0, 3, 1, 2)
HTR = list(cached("her_train", lambda: load_heritage(h_train, 192)))
HVA = torch.from_numpy(cached("her_val", lambda: load_heritage_eval(h_val))).permute(0, 3, 1, 2)

def land_batches(rng):
    idx = torch.from_numpy(rng.permutation(len(LTR)))
    for s in range(0, len(idx) - BS + 1, BS):
        x = LTR[idx[s:s + BS]]; i, j = rng.integers(0, 144 - SIZE + 1, 2)
        x = x[:, :, i:i + SIZE, j:j + SIZE]
        if rng.random() < 0.5: x = x.flip(3)
        x = x.to(dev); yield x[:, :1], x[:, 1:]
CROPS_PER_IMAGE = 8
def her_batches(rng):
    """random-scale random crops from heritage photos (short side 192 -> crop 128..192 -> resize 128)."""
    order = np.repeat(np.arange(len(HTR)), CROPS_PER_IMAGE); rng.shuffle(order)
    for s in range(0, len(order) - BS + 1, BS):
        crops = []
        for k in order[s:s + BS]:
            im = HTR[k]; h, w = im.shape[:2]; c = int(rng.integers(SIZE, min(h, w) + 1))
            y, x = int(rng.integers(0, h - c + 1)), int(rng.integers(0, w - c + 1))
            cr = cv2.resize(im[y:y + c, x:x + c], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            if rng.random() < 0.5: cr = cr[:, ::-1]
            crops.append(np.ascontiguousarray(cr))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(dev)
        yield x[:, :1], x[:, 1:]

# ---------------- models: U-Net generator (ResNet-34 encoder) + conditional PatchGAN ----------------
class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))
class ResUNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4 = Up(512, 256, 256); self.u3 = Up(256, 128, 128); self.u2 = Up(128, 64, 64); self.u1 = Up(64, 64, 64)
        self.u0 = Up(64, 1, 32); self.head = nn.Sequential(nn.Conv2d(32, 2, 1), nn.Tanh())
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, L):
        x = (((L + 1) / 2).repeat(1, 3, 1, 1) - self.m) / self.s
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        y = self.u4(s4, s3); y = self.u3(y, s2); y = self.u2(y, s1); y = self.u1(y, s0); y = self.u0(y, L)
        return self.head(y)
def patch_disc(cin=3, nf=64):
    def blk(i, o, s, norm=True):
        return [nn.Conv2d(i, o, 4, s, 1, bias=not norm)] + ([nn.BatchNorm2d(o)] if norm else []) + [nn.LeakyReLU(0.2, True)]
    return nn.Sequential(*blk(cin, nf, 2, False), *blk(nf, nf * 2, 2), *blk(nf * 2, nf * 4, 2), *blk(nf * 4, nf * 8, 1),
                         nn.Conv2d(nf * 8, 1, 4, 1, 1))

@torch.no_grad()
def val_l1(G, V):
    G.eval(); r = float(torch.cat([F.l1_loss(G(V[s:s + 64, :1].to(dev)), V[s:s + 64, 1:].to(dev), reduction="none").mean((1, 2, 3)).cpu()
                                    for s in range(0, len(V), 64)]).mean()); G.train(); return r

# ---------------- resumable phase runner ----------------
CK = f"{OUT}/ckpt_last.pt"
state = torch.load(CK, map_location="cpu", weights_only=False) if os.path.exists(CK) else {"phase_idx": 0, "epoch": 0, "hist": {}}
if os.path.exists(CK): log(f"RESUMING phase {PHASES[state['phase_idx']][0] if state['phase_idx'] < len(PHASES) else 'done'} epoch {state['epoch']}")
G = D = oG = oD = None
def build_for(pi):
    """creates models/optimisers for phase index pi, initialised from the right parent weights"""
    global G, D, oG, oD
    name = PHASES[pi][0]
    G = ResUNet().to(dev); D = patch_disc().to(dev)
    if name in ("B1",): G.load_state_dict(torch.load(f"{OUT}/G_landscape.pt", map_location=dev))
    if name in ("A2", "B2", "C2"): G.load_state_dict(torch.load(f"{OUT}/G_{name[0]}1_end.pt", map_location=dev))
    if name == "B2": D.load_state_dict(torch.load(f"{OUT}/D_landscape.pt", map_location=dev))
    if name.endswith("1"):
        oG = torch.optim.Adam(G.parameters(), lr=1e-4 if name != "B1" else 5e-5); oD = None
    else:
        lr = 2e-4 if name == "A2" else 1e-4
        oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
while state["phase_idx"] < len(PHASES):
    pi = state["phase_idx"]; name, E = PHASES[pi]
    build_for(pi)
    if state["epoch"] > 0:                                  # restore mid-phase
        G.load_state_dict(state["G"]); oG.load_state_dict(state["oG"])
        if oD is not None: D.load_state_dict(state["D"]); oD.load_state_dict(state["oD"])
    V = LVA if name[0] == "A" else HVA
    while state["epoch"] < E:
        ep = state["epoch"]; t0 = time.time(); rng = np.random.default_rng(SEED * 1000 + pi * 100 + ep)
        gen = land_batches(rng) if name[0] == "A" else her_batches(rng)
        acc = {}; n = 0
        for L, ab in gen:
            if name.endswith("1"):
                loss = F.l1_loss(G(L), ab); oG.zero_grad(); loss.backward(); oG.step(); rec = {"l1": loss.item()}
            else:
                fake = G(L); pr = D(torch.cat([L, ab], 1)); pf = D(torch.cat([L, fake.detach()], 1))
                d = 0.5 * (bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf))); oD.zero_grad(); d.backward(); oD.step()
                pf = D(torch.cat([L, fake], 1)); ga = bce(pf, torch.ones_like(pf)); gl = F.l1_loss(fake, ab)
                g = ga + LAMBDA * gl; oG.zero_grad(); g.backward(); oG.step()
                rec = {"d": d.item(), "g_adv": ga.item(), "g_l1": gl.item(),
                       "d_real": torch.sigmoid(pr).mean().item(), "d_fake": torch.sigmoid(pf).mean().item()}
            for k, v in rec.items(): acc[k] = acc.get(k, 0) + v
            n += 1
        rec = {"epoch": ep + 1, **{k: v / n for k, v in acc.items()}, "val_l1": val_l1(G, V), "sec": time.time() - t0}
        state["hist"].setdefault(name, []).append(rec); state["epoch"] = ep + 1
        log(f"[{name}] epoch {ep + 1}/{E}  " + "  ".join(f"{k} {v:.4f}" for k, v in rec.items() if k not in ("epoch", "sec")) + f"  {rec['sec']:.0f}s")
        state.update({"G": G.state_dict(), "oG": oG.state_dict(), "D": D.state_dict() if oD else None, "oD": oD.state_dict() if oD else None})
        torch.save(state, CK + ".tmp"); os.replace(CK + ".tmp", CK)
        json.dump(state["hist"], open(f"{OUT}/history.json", "w"), indent=1)
    # phase end: export weights
    torch.save(G.state_dict(), f"{OUT}/G_{name}_end.pt")
    if name == "A2": torch.save(G.state_dict(), f"{OUT}/G_landscape.pt"); torch.save(D.state_dict(), f"{OUT}/D_landscape.pt")
    if name == "B2": torch.save(G.state_dict(), f"{OUT}/G_heritage_ft.pt")
    if name == "C2": torch.save(G.state_dict(), f"{OUT}/G_heritage_only.pt")
    log(f"PHASE {name} DONE")
    state = {"phase_idx": pi + 1, "epoch": 0, "hist": state["hist"]}
    torch.save(state, CK + ".tmp"); os.replace(CK + ".tmp", CK)
log("ALL DONE")
