"""Builds heritage_v3_resume.ipynb: one Run All resumes training from the newest checkpoint, then evaluates.
usage: python make_resume_notebook.py <out.ipynb>"""
import json, sys
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# ColorMender v3: resume training + evaluation (Nepali heritage monuments)

**Inputs (Add Input):** one private dataset containing the `kit/` folder **and** the `kaggle_sync/` folder from
`heritage-image-colorization/` of this repository. `kaggle_sync/` holds the latest checkpoint; without it, training starts from scratch.

**Settings:** Accelerator **GPU T4 x2**, Internet **On**.

**Headless (PC can be off):** *Save Version → Save & Run All (Commit)*. Kaggle runs it to completion (≤ 12 h) and keeps
`/kaggle/working` as the version's output. Download `heritage_v3_outputs.zip` from the Output tab afterwards.
""")

code("""
import os, glob, shutil, subprocess, sys
subprocess.run("pip -q install lpips torch-fidelity", shell=True)
W = "/kaggle/working"
for d in ["cm/nepal", "v3", "results", "v3eval"]: os.makedirs(f"{W}/{d}", exist_ok=True)
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=os.path.getmtime)
    return hits[-1] if hits else None
copy = {"v3_train.py": W, "v3_eval.py": W, "v3_eval_orig.py": W, "eval_file_list.json": f"{W}/results",
        "generator_model.h5": f"{W}/cm", "colorization_deploy_v2.prototxt": f"{W}/cm",
        "colorization_release_v2.caffemodel": f"{W}/cm", "pts_in_hull.npy": f"{W}/cm"}
for n, dst in copy.items():
    p = find(n); assert p, f"{n} missing from the attached dataset"; shutil.copy(p, dst)
for p in glob.glob("/kaggle/input/**/nepal/*.jpg", recursive=True): shutil.copy(p, f"{W}/cm/nepal/")
# checkpoint + finished phase weights + logs (only if the session does not already have newer ones)
restored = []
for pat in ["ckpt_last.pt", "G_*.pt", "D_landscape.pt", "history.json", "train.log", "split.json"]:
    for p in glob.glob(f"/kaggle/input/**/{pat}", recursive=True):
        dst = f"{W}/v3/{os.path.basename(p)}"
        if not os.path.exists(dst): shutil.copy(p, dst); restored.append(os.path.basename(p))
print("restored:", sorted(set(restored)) or "nothing (fresh start)")
""")

code("""
# training: resumes automatically from v3/ckpt_last.pt; streams the log
p = subprocess.Popen(f"cd {W} && python v3_train.py", shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if "it/s" not in line: print(line, end="")
assert p.wait() == 0, "training failed - see log above"
""")

code("""
# evaluation: original Keras model (GPU 1), then all methods
for s in ["v3_eval_orig.py", "v3_eval.py"]:
    r = subprocess.run(f"cd {W} && python {s}", shell=True, capture_output=True, text=True)
    print(r.stdout[-6000:]); assert r.returncode == 0, r.stderr[-3000:]
""")

code("""
import zipfile
with zipfile.ZipFile(f"{W}/heritage_v3_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for d in ["v3", "v3eval"]:
        for f in os.listdir(f"{W}/{d}"):
            p = f"{W}/{d}/{f}"
            if os.path.isfile(p) and not f.endswith(".npy") and f != "cache": z.write(p, f"{d}/{f}")
print("Download heritage_v3_outputs.zip from the Output tab.")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]: c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf8"), indent=1); print("written", sys.argv[1])
