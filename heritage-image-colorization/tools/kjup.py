"""Minimal client for a remote Jupyter server (Kaggle session proxy).
usage:
  python kjup.py <env_file> start
  python kjup.py <env_file> exec <code_file> [timeout_s]
  python kjup.py <env_file> upload <local_file> <remote_path>
  python kjup.py <env_file> download <remote_path> <local_file>
The session URL is read from KAGGLE_GPU in env_file and is never printed."""
import sys, os, json, uuid, base64, time
import requests, websocket

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_id.txt")
env_file, cmd = sys.argv[1], sys.argv[2]
BASE = [l.split("=", 1)[1].strip().strip('"\'') for l in open(env_file) if l.startswith("KAGGLE_GPU=")][0].rstrip("/")
S = requests.Session()

def start():
    r = S.post(BASE + "/api/kernels", json={"name": "python3"}, timeout=60); r.raise_for_status()
    open(STATE, "w").write(r.json()["id"]); print("kernel started")

def kid():
    k = open(STATE).read().strip()
    ids = [x["id"] for x in S.get(BASE + "/api/kernels", timeout=30).json()]
    if k not in ids: raise SystemExit("kernel gone - run start")
    return k

def execute(code, timeout):
    ws_url = BASE.replace("https://", "wss://") + f"/api/kernels/{kid()}/channels"
    ws = websocket.create_connection(ws_url, timeout=60)
    msg_id = uuid.uuid4().hex
    ws.send(json.dumps({"header": {"msg_id": msg_id, "username": "c", "session": uuid.uuid4().hex,
                                   "msg_type": "execute_request", "version": "5.3"},
                        "parent_header": {}, "metadata": {}, "channel": "shell",
                        "content": {"code": code, "silent": False, "store_history": False,
                                    "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}}))
    t0 = time.time(); ok = True
    while True:
        if time.time() - t0 > timeout: print("\n[client timeout - code may still be running]"); break
        try: m = json.loads(ws.recv())
        except websocket.WebSocketTimeoutException: continue
        if m.get("parent_header", {}).get("msg_id") != msg_id: continue
        t, c = m["msg_type"], m["content"]
        if t == "stream": sys.stdout.write(c["text"].encode("ascii","replace").decode()); sys.stdout.flush()
        elif t in ("execute_result", "display_data"):
            d = c.get("data", {})
            print(d.get("text/plain", "") if "image/png" not in d else "[image]")
        elif t == "error": ok = False; print("ERROR:", c["ename"], c["evalue"]); print("\n".join(c["traceback"][-3:]))
        elif t == "status" and c["execution_state"] == "idle": break
    ws.close()
    sys.exit(0 if ok else 1)

def upload(local, remote, chunk=16 * 1024 * 1024):
    size = os.path.getsize(local); n = 0
    with open(local, "rb") as f:
        while True:
            b = f.read(chunk)
            last = f.tell() >= size
            n += 1
            body = {"type": "file", "format": "base64", "name": os.path.basename(remote), "path": remote,
                    "content": base64.b64encode(b).decode(), "chunk": -1 if last else n}
            if size <= chunk: body.pop("chunk")
            for attempt in range(4):
                try:
                    r = S.put(BASE + "/api/contents/" + remote, json=body, timeout=300); r.raise_for_status(); break
                except Exception as e:
                    if attempt == 3: raise
                    time.sleep(3)
            print(f"  {os.path.basename(local)}: {min(f.tell(), size) / 1e6:.0f}/{size / 1e6:.0f} MB", flush=True)
            if last: break

def download(remote, local):
    r = S.get(BASE + "/api/contents/" + remote, params={"content": 1, "format": "base64", "type": "file"}, timeout=300)
    r.raise_for_status()
    open(local, "wb").write(base64.b64decode(r.json()["content"])); print("saved", local)

def stop():
    S.delete(BASE + f"/api/kernels/{kid()}", timeout=60).raise_for_status(); print("kernel stopped")

if cmd == "start": start()
elif cmd == "stop": stop()
elif cmd == "exec": execute(open(sys.argv[3], encoding="utf8").read(), int(sys.argv[4]) if len(sys.argv) > 4 else 600)
elif cmd == "upload": upload(sys.argv[3], sys.argv[4])
elif cmd == "download": download(sys.argv[3], sys.argv[4])
