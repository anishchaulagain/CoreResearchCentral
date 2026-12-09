"""Resume heritage_v3 training in a NEW live Kaggle session (proxy URL in .env as KAGGLE_GPU).
usage (from heritage-image-colorization/):  python tools/recover_live.py <path to .env>
Uploads kit/ + the newest checkpoint files from kaggle_sync/, then restarts training in the background.
Afterwards restart the laptop mirror:  python tools/sync_v3.py <path to .env> kaggle_sync"""
import os, sys, subprocess, glob
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
KIT, SYNC = os.path.join(ROOT, "kit"), os.path.join(ROOT, "kaggle_sync")
env = sys.argv[1]; kj = os.path.join(HERE, "kjup.py")
def run(*a):
    print(">", " ".join(os.path.basename(x) for x in a[:3])); subprocess.run([sys.executable, "-I", kj, env, *a], check=True)
open(os.path.join(HERE, "_mk.py"), "w").write(
    'import os\nfor d in ["cm/nepal","v3","results","v3eval"]: os.makedirs("/kaggle/working/"+d, exist_ok=True)\n'
    'import subprocess; subprocess.run("pip -q install lpips torch-fidelity", shell=True); print("dirs ready")\n')
run("start"); run("exec", os.path.join(HERE, "_mk.py"), "600")
up = {"v3_train.py": "v3_train.py", "v3_eval.py": "v3_eval.py", "v3_eval_orig.py": "v3_eval_orig.py",
      "eval_file_list.json": "results/eval_file_list.json", "pts_in_hull.npy": "cm/pts_in_hull.npy",
      "colorization_deploy_v2.prototxt": "cm/colorization_deploy_v2.prototxt",
      "colorization_release_v2.caffemodel": "cm/colorization_release_v2.caffemodel", "generator_model.h5": "cm/generator_model.h5"}
for local, remote in up.items(): run("upload", os.path.join(KIT, local), remote)
for p in sorted(glob.glob(os.path.join(KIT, "nepal", "*.jpg"))): run("upload", p, "cm/nepal/" + os.path.basename(p))
for pat in ["ckpt_last.pt", "G_*.pt", "D_landscape.pt", "history.json", "train.log", "split.json"]:
    for p in glob.glob(os.path.join(SYNC, pat)): run("upload", p, "v3/" + os.path.basename(p))
open(os.path.join(HERE, "_go.py"), "w").write(
    'import subprocess, time\nsubprocess.Popen("cd /kaggle/working && nohup python v3_train.py >> v3/stdout.log 2>&1 &", shell=True)\n'
    'time.sleep(120); print(open("/kaggle/working/v3/stdout.log").read()[-1500:])\n')
run("exec", os.path.join(HERE, "_go.py"), "400")
print("Training resumed. Now restart the mirror (see docstring).")
