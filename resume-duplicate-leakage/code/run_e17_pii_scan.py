"""E17 - personal-data scan of the five corpora (for the ethics section). Counts only; prints no personal data.
Patterns on the ORIGINAL (un-normalised) text: e-mail addresses, phone numbers, URLs (incl. LinkedIn), street-address cues, and
LiveCareer-style placeholders (e.g. 'City , State' / 'Company Name'), which indicate anonymisation by the publisher.
usage: python run_e17_pii_scan.py <data/raw dir> <out json>"""
import re, sys, json
import pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]
load = {
    "Kaggle-962": lambda: pd.read_csv(f"{RAW}/kaggle_updated_962.csv").Resume,
    "LiveCareer": lambda: pd.read_parquet(f"{RAW}/livecareer/part0.parquet").Resume_str,
    "ResumeAtlas": lambda: pd.read_parquet(f"{RAW}/resumeatlas/part0.parquet").Text,
    "InferencePrince": lambda: pd.read_parquet(f"{RAW}/inferenceprince/part0.parquet").Resume_test,
    "LLM-synthetic": lambda: pd.read_parquet(f"{RAW}/azharali/part0.parquet").Resume,
}
PAT = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}"),
    "email_obfuscated": re.compile(r"\b[\w.+-]+(?:gmail|yahoo|hotmail|outlook|rediffmail)com\b", re.I),
    "phone": None,   # handled by is_phone(): 10-13 digits with separators, excluding runs of 4-digit years
    "url": re.compile(r"(?:https?://|www\.)\S+|linkedin\.com\S*|github\.com\S*", re.I),
    "linkedin": re.compile(r"linkedin", re.I),
    "address_cue": re.compile(r"\b(?:street|st\.|avenue|ave\.|road|rd\.|apt|nagar|colony|pin ?code|zip)\b", re.I),
    "placeholder_city_state": re.compile(r"\bCity\s*,\s*State\b"),
    "placeholder_company_name": re.compile(r"\bCompany Name\b"),
}
CAND = re.compile(r"\+?\(?\d[\d\s().-]{8,18}\d")
YEARS = re.compile(r"(?:(?:19|20)\d\d)+")
def is_phone(t):
    for m in CAND.finditer(t):
        d = re.sub(r"\D", "", m.group(0))
        if 10 <= len(d) <= 13 and not YEARS.fullmatch(d): return True
    return False
res = {}
for name, f in load.items():
    s = f().astype(str); n = len(s)
    r = {"documents": n}
    for k, p in PAT.items():
        r[k] = round(float(s.map((lambda t: is_phone(t)) if p is None else (lambda t, p=p: bool(p.search(t)))).mean()), 4)
    r["any_direct_contact"] = round(float(s.map(lambda t: bool(PAT["email"].search(t) or PAT["email_obfuscated"].search(t)
                                                              or is_phone(t) or PAT["linkedin"].search(t))).mean()), 4)
    res[name] = r
json.dump(res, open(OUT, "w"), indent=2)
print(pd.DataFrame(res).T.to_string())
