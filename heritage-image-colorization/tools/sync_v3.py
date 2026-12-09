"""Mirror /kaggle/working/v3 (logs, history, split, finished model weights) to the laptop every few minutes.
usage: python sync_v3.py <env_file> <local_dir> [eval]"""
import sys, os, time, json, base64, requests
env_file, LOCAL = sys.argv[1], sys.argv[2]
REMOTE = sys.argv[3] if len(sys.argv) > 3 else "v3"
BASE = [l.split("=", 1)[1].strip().strip('"\'') for l in open(env_file) if l.startswith("KAGGLE_GPU=")][0].rstrip("/")
os.makedirs(LOCAL, exist_ok=True)
seen = {}
WANT = lambda n: n.endswith((".log", ".json", ".csv", ".png", ".zip")) or (n.startswith("G_") and n.endswith(".pt")) or n == "D_landscape.pt"
def listing():
    r = requests.get(f"{BASE}/api/contents/{REMOTE}", params={"content": 1}, timeout=60); r.raise_for_status()
    return [c for c in r.json()["content"] if c["type"] == "file"]
def fetch(name):
    r = requests.get(f"{BASE}/api/contents/{REMOTE}/{name}", params={"content": 1, "format": "base64", "type": "file"}, timeout=900)
    r.raise_for_status(); data = base64.b64decode(r.json()["content"])
    open(os.path.join(LOCAL, name + ".part"), "wb").write(data); os.replace(os.path.join(LOCAL, name + ".part"), os.path.join(LOCAL, name))
for it in range(200):
    try:
        for c in listing():
            n = c["name"]
            full_ckpt = n == "ckpt_last.pt" and it % 5 == 0          # full resume state (~330 MB) every ~15 min
            if (WANT(n) or full_ckpt) and seen.get(n) != c["last_modified"]:
                fetch(n); seen[n] = c["last_modified"]
                if n == "ckpt_last.pt": print(time.strftime("%H:%M"), "resume checkpoint saved locally", flush=True)
        logp = os.path.join(LOCAL, "train.log" if REMOTE == "v3" else "eval.log")
        last = open(logp).read().strip().splitlines()[-1] if os.path.exists(logp) else ""
        print(time.strftime("%H:%M"), last[:150], flush=True)
        if "ALL DONE" in last or "EVAL DONE" in last: print("FINISHED"); break
        out = os.path.join(LOCAL, "stdout.log")
        if os.path.exists(out) and "Traceback" in open(out, errors="ignore").read(): print("FAILED"); break
    except Exception as e:
        print(time.strftime("%H:%M"), "sync error:", type(e).__name__, str(e)[:120], flush=True)
    time.sleep(180)
