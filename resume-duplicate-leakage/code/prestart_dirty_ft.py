"""Start the E12 dirty-protocol fine-tuning early on idle GPUs, using run_nlp_extras.py's own code for the data and folds,
so that when run_nlp_extras.py reaches E12 its workers find the checkpoints and skip them."""
import os, sys, json, pickle, subprocess
HERE = "/kaggle/working/nirnaya"; os.chdir(HERE)
src = open(f"{HERE}/run_nlp_extras.py", encoding="utf-8").read()
head = src[:src.index("# ======================= E11")]
head = "\n".join(l for l in head.splitlines() if "y_clean = np.load" not in l)      # OOF not written yet
g = {"__file__": f"{HERE}/run_nlp_extras.py", "__name__": "prestart"}
exec(head, g)
cfg_line = next(l for l in src.splitlines() if l.startswith("cfg = {"))
jobs_line = next(l for l in src.splitlines() if l.startswith("jobs = [("))
exec("from sklearn.model_selection import StratifiedKFold\n"
     "dfolds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dirty, dirty.y))\n" + cfg_line + "\n" + jobs_line, g)
OUT = g["OUT"]; FT_DIR = f"{OUT}/finetune_dirty"; os.makedirs(FT_DIR, exist_ok=True)
pickle.dump({"texts": g["dirty"].norm.tolist(), "y": g["dirty"].y.tolist(),
             "folds": [(a.tolist(), b.tolist()) for a, b in g["dfolds"]], "cfg": g["cfg"]}, open(f"{FT_DIR}/shared.pkl", "wb"))
jobs = g["jobs"]; print("dirty", len(g["dirty"]), "cfg", g["cfg"], "jobs", jobs, flush=True)
for gpu in range(2):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    subprocess.Popen(["python", "-u", f"{OUT}/finetune/ft_worker.py", f"{FT_DIR}/shared.pkl", json.dumps(jobs[gpu::2]), FT_DIR],
                     stdout=open(f"{FT_DIR}/worker_gpu{gpu}.log", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
print("launched", flush=True)
