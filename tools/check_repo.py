"""Repository guard: stops papers, data, weights, personal data and secrets from being committed.

usage: python tools/check_repo.py [files...]
       With no arguments it checks every file git would commit (tracked plus untracked, not ignored).
       pre-commit passes the staged files; CI runs it with no arguments.
Exit code 1 lists every problem found.
"""
import json, os, re, subprocess, sys
from pathlib import PurePosixPath

MAX_BYTES = 5 * 1024 * 1024
TEMPLATE_DIR = "templates/"
# document formats are allowed only as publisher templates
PAPER_EXT = {".docx", ".doc", ".pdf", ".tex", ".bbl", ".aux", ".sty", ".cls", ".bst", ".bib"}
BLOCKED_EXT = {".env", ".xlsx", ".xls", ".parquet", ".pt", ".pth", ".ckpt", ".h5", ".onnx", ".caffemodel",
               ".npz", ".pkl", ".pickle", ".zip", ".7z", ".tar", ".gz", ".safetensors", ".bin"}
BLOCKED_PATH = [re.compile(p) for p in (
    r"^[^/]+/paper/",                          # each project's local paper workspace
    r"(^|/)\.env",                             # secrets (.env, .env.local, ...)
    r"(^|/)_key_do_not_open",                  # annotation key
    r"(^|/)E16a_(pairs|sheet)_annotator",      # annotation sheets (résumé text)
    r"(^|/)E14c_pair_samples",                 # table with résumé snippets
    r"(^|/)data/raw/",
    r"(^|/)kit/nepal/",
)]
SECRET = [(re.compile(p), what) for p, what in (
    (r"hf_[A-Za-z0-9]{30,}", "Hugging Face token"),
    (r"ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}", "GitHub token"),
    (r"KGAT_[A-Za-z0-9]{20,}", "Kaggle API token"),
    (r"AKIA[0-9A-Z]{16}", "AWS key"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"https?://[^\s\"']*kaggle[^\s\"']*/proxy[^\s\"']*", "Kaggle session proxy URL"),
    (r"[?&](token|key|secret)=[A-Za-z0-9_\-]{16,}", "credential in URL"),
)]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_OK = re.compile(r"noreply@|@example\.|@users\.noreply\.github\.com")
DATA_EXT = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".log"}


def candidate_files():
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, check=True)
    return [f for f in out.stdout.splitlines() if f]


def check(path):
    p = path.replace("\\", "/"); ext = PurePosixPath(p).suffix.lower(); problems = []
    if not os.path.isfile(path):
        return problems
    if os.path.getsize(path) > MAX_BYTES:
        problems.append(f"larger than {MAX_BYTES // 2**20} MB (use a release asset or keep it local)")
    if ext in BLOCKED_EXT or p.endswith("/.env") or p == ".env":
        problems.append(f"blocked file type {ext or p} (data, weights or secrets)")
    if ext in PAPER_EXT and not p.startswith(TEMPLATE_DIR):
        problems.append("paper/document file outside templates/ (papers stay in the local paper/ folders)")
    for rx in BLOCKED_PATH:
        if rx.search(p) and not p.startswith(TEMPLATE_DIR):
            problems.append(f"blocked path ({rx.pattern})")
    if ext in {".docx", ".xlsx", ".npy", ".png", ".jpg", ".pdf"} or os.path.getsize(path) > MAX_BYTES:
        return problems
    text = open(path, encoding="utf-8", errors="ignore").read()
    for rx, what in SECRET:
        if rx.search(text):
            problems.append(f"possible {what}")
    if ext in DATA_EXT and p.split("/")[0] != TEMPLATE_DIR.rstrip("/"):
        bad = [m for m in EMAIL.findall(text) if not EMAIL_OK.search(m)]
        if bad:
            problems.append(f"{len(bad)} e-mail address(es) in a data file (personal data?)")
    if ext == ".ipynb":
        try:
            nb = json.loads(text)
            if any(c.get("outputs") for c in nb.get("cells", [])):
                problems.append("notebook has saved outputs (clear them: they can contain data)")
        except json.JSONDecodeError:
            problems.append("notebook is not valid JSON")
    return problems


def main(argv):
    files = argv or candidate_files()
    failed = 0
    for f in files:
        for msg in check(f):
            print(f"{f}: {msg}"); failed += 1
    print(f"check_repo: {len(files)} files checked, {failed} problem(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
