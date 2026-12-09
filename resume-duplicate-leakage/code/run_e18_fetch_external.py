"""E18 step 1 - download the two external corpora and report their label sets (no modelling yet).
Djinni:   Hugging Face lang-uk/recruitment-dataset-candidate-profiles-english (MIT; Drushchak & Romanyshyn, UNLP 2024)
JT-2020:  github.com/florex/resume_corpus (Jiechieu & Tsopze, Neural Comput. Appl. 2021; no licence file -> evaluation only)"""
import os, io, glob, json, zipfile, urllib.request
import pandas as pd
W = "/kaggle/working/dup_rev"; D = f"{W}/external"; os.makedirs(D, exist_ok=True)
out = {}
# ---- Djinni ----
from huggingface_hub import snapshot_download
p = snapshot_download("lang-uk/recruitment-dataset-candidate-profiles-english", repo_type="dataset", local_dir=f"{D}/djinni")
files = sorted(glob.glob(f"{D}/djinni/**/*.parquet", recursive=True))
dj = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
print("djinni files", [os.path.basename(f) for f in files], "rows", len(dj), "cols", dj.columns.tolist(), flush=True)
lab = "Primary Keyword" if "Primary Keyword" in dj.columns else [c for c in dj.columns if "keyword" in c.lower()][0]
vc = dj[lab].value_counts(); print(vc.to_string(), flush=True)
txt = "CV" if "CV" in dj.columns else dj.columns[0]
out["djinni"] = {"rows": len(dj), "label_column": lab, "text_column": txt, "labels": vc.to_dict(),
                 "median_words": int(dj[txt].astype(str).str.split().str.len().median())}
# ---- Jiechieu & Tsopze corpus ----
for name in ["resumes_corpus.zip", "resume_samples.zip"]:
    url = f"https://github.com/florex/resume_corpus/raw/master/{name}"
    try:
        b = urllib.request.urlopen(url, timeout=300).read(); open(f"{D}/{name}", "wb").write(b); print("downloaded", name, len(b) // 1_000_000, "MB", flush=True)
    except Exception as e: print("failed", name, e, flush=True)
z = zipfile.ZipFile(f"{D}/resumes_corpus.zip"); names = z.namelist()
labs = {}
for n in names:
    if n.endswith(".lab"):
        labs[n[:-4]] = [l.strip() for l in z.read(n).decode("utf-8", "ignore").split() if l.strip()]
rows = []
for stem, ls in labs.items():
    t = stem + ".txt"
    if t in names: rows.append({"id": os.path.basename(stem), "labels": ls, "text": z.read(t).decode("utf-8", "ignore")})
jt = pd.DataFrame(rows); jt["n_labels"] = jt.labels.str.len()
jt.to_parquet(f"{D}/jt2020.parquet")
single = jt[jt.n_labels == 1]
print("JT resumes", len(jt), "single-label", len(single), flush=True)
print(single.labels.str[0].value_counts().to_string(), flush=True)
out["jt2020"] = {"resumes": len(jt), "single_label": len(single), "labels_single": single.labels.str[0].value_counts().to_dict(),
                 "median_words": int(jt.text.str.split().str.len().median())}
json.dump(out, open(f"{D}/E18_external_overview.json", "w"), indent=1, default=int)
print("E18 FETCH DONE", flush=True)
