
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
