"""Tiny client for a running Kaggle notebook session exposed through its Jupyter proxy URL.
The URL (which embeds an auth token) is read as KAGGLE_GPU from the nearest .env in a parent folder and is never printed.

  python kaggle_remote.py upload <local> <remote_path>
  python kaggle_remote.py newkernel                       -> prints kernel id (saved to .kernel_id)
  python kaggle_remote.py exec <code-file|-> [timeout_s]  -> runs code in our kernel, streams output
  python kaggle_remote.py cat <remote_path> [tail_lines]
  python kaggle_remote.py download <remote_path> <local>
  python kaggle_remote.py ls [remote_dir]
"""
import base64, json, os, sys, time, uuid, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = next(d / ".env" for d in HERE.parents if (d / ".env").exists())
BASE = next(l.split("=", 1)[1].strip().strip('"') for l in ENV.read_text(encoding="utf-8").splitlines()
            if l.startswith(os.environ.get("KAGGLE_ENV_KEY", "KAGGLE_NLP") + "=")).rstrip("/")
HDR = {"User-Agent": "nirnaya-client", "Content-Type": "application/json"}
KID_FILE = HERE / ".kernel_id"

def api(method, path, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw else None

def upload(local, remote):
    parts = remote.strip("/").split("/")
    for i in range(1, len(parts)):                          # make parent dirs
        d = "/".join(parts[:i])
        try: api("GET", f"/api/contents/{d}?content=0")
        except Exception: api("PUT", f"/api/contents/{d}", {"type": "directory"})
    data = Path(local).read_bytes(); CH = 8 * 1024 * 1024
    chunks = [data[i:i + CH] for i in range(0, len(data), CH)] or [b""]
    for n, c in enumerate(chunks, 1):
        body = {"type": "file", "format": "base64", "content": base64.b64encode(c).decode()}
        if len(chunks) > 1: body["chunk"] = -1 if n == len(chunks) else n
        api("PUT", f"/api/contents/{remote}", body, timeout=600)
    print(f"uploaded {local} -> {remote} ({len(data)/1e6:.1f} MB)")

def newkernel():
    k = api("POST", "/api/kernels", {"name": "python3"}); KID_FILE.write_text(k["id"]); print(k["id"])

def execute(code, timeout=600):
    import websocket
    kid = KID_FILE.read_text().strip()
    ws = websocket.create_connection(BASE.replace("https://", "wss://") + f"/api/kernels/{kid}/channels",
                                     timeout=timeout, header=["User-Agent: nirnaya-client"])
    mid = uuid.uuid4().hex
    ws.send(json.dumps({"header": {"msg_id": mid, "username": "nirnaya", "session": uuid.uuid4().hex, "msg_type": "execute_request", "version": "5.3"},
                        "parent_header": {}, "metadata": {}, "channel": "shell",
                        "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}}))
    t0, status = time.time(), None
    while time.time() - t0 < timeout:
        m = json.loads(ws.recv())
        if m.get("parent_header", {}).get("msg_id") != mid: continue
        t, c = m["msg_type"], m["content"]
        if t == "stream": sys.stdout.write(c["text"]); sys.stdout.flush()
        elif t in ("execute_result", "display_data"): print(c["data"].get("text/plain", ""))
        elif t == "error": print("\n".join(c["traceback"])); status = "error"
        elif t == "execute_reply": status = status or c["status"]
        elif t == "status" and c["execution_state"] == "idle" and status: break
    ws.close(); return status

def cat(remote, tail=None):
    j = api("GET", f"/api/contents/{remote}?type=file&format=text")
    lines = j["content"].splitlines(); print("\n".join(lines[-int(tail):] if tail else lines))

def download(remote, local):
    j = api("GET", f"/api/contents/{remote}?type=file&format=base64", timeout=600)
    Path(local).write_bytes(base64.b64decode(j["content"])); print(f"downloaded {remote} -> {local}")

if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "upload": upload(a[0], a[1])
    elif cmd == "newkernel": newkernel()
    elif cmd == "exec":
        code = sys.stdin.read() if a[0] == "-" else Path(a[0]).read_text(encoding="utf-8")
        sys.exit(0 if execute(code, int(a[1]) if len(a) > 1 else 600) == "ok" else 1)
    elif cmd == "cat": cat(a[0], a[1] if len(a) > 1 else None)
    elif cmd == "download": download(a[0], a[1])
    elif cmd == "ls":
        j = api("GET", f"/api/contents/{a[0] if a else ''}"); print([(c["name"], c["type"], c.get("size")) for c in j["content"]])
