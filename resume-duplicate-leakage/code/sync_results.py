"""Mirror Kaggle outputs to ./kaggle_results via the Jupyter contents API (no kernel needed).
Downloads only files that are new or whose size / mtime changed.  Usage: python sync_results.py [loop_minutes]"""
import json, sys, time, base64
from pathlib import Path
import kaggle_remote as k

ROOTS = ["nirnaya_outputs", "nirnaya_quick"]
LOGS = ["nirnaya/full.log", "nirnaya/quick.log", "nirnaya/chain.log", "nirnaya/quick_extras.log"]
DST = Path(__file__).with_name("kaggle_results"); DST.mkdir(exist_ok=True)
STATE = DST / ".sync_state.json"
state = json.loads(STATE.read_text()) if STATE.exists() else {}

def walk(path):
    j = k.api("GET", f"/api/contents/{path}?content=1", timeout=60)
    for c in j["content"]:
        if c["type"] == "directory": yield from walk(c["path"])
        else: yield c

def fetch(path, sig):
    if state.get(path) == sig: return 0
    j = k.api("GET", f"/api/contents/{path}?type=file&format=base64", timeout=900)
    out = DST / path; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(j["content"])); state[path] = sig; return 1

def once():
    n = 0
    for r in ROOTS:
        try:
            for c in walk(r):
                if c["name"].endswith(".zip") and c.get("size", 0) > 300e6: continue
                try: n += fetch(c["path"], f'{c.get("size")}|{c.get("last_modified")}')
                except Exception as e: print("  fail", c["path"], type(e).__name__, flush=True)
        except Exception as e: print("  cannot list", r, type(e).__name__, flush=True)
    for p in LOGS:
        try:
            j = k.api("GET", f"/api/contents/{p}?content=0", timeout=60)
            n += fetch(p, f'{j.get("size")}|{j.get("last_modified")}')
        except Exception: pass
    STATE.write_text(json.dumps(state)); return n

if __name__ == "__main__":
    loop = float(sys.argv[1]) if len(sys.argv) > 1 else 0
    while True:
        n = once(); print(time.strftime("%H:%M"), "synced", n, "new/changed files;", len(state), "tracked", flush=True)
        if not loop: break
        time.sleep(loop * 60)
