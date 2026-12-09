"""Score the manual duplicate annotation once both workbooks are filled in.
usage: python score_annotations.py [band_counts.json]
Reads E16a_pairs_annotator1.xlsx / _annotator2.xlsx (column 'same_resume (yes/no)') and the hidden key.
Reports: Cohen's kappa between annotators; the adjudicated label (agreement, or 'adjudicated' column if you add one
for disagreements); and precision / recall / F1 of each detector at its operating threshold, both on the sample and
weighted by the population size of each cosine band (band_counts.json from E16 band counts), which corrects for the
stratified sampling. Writes E16a_annotation_results.json next to this script."""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
a1 = pd.read_excel("E16a_pairs_annotator1.xlsx", sheet_name="Pairs"); a2 = pd.read_excel("E16a_pairs_annotator2.xlsx", sheet_name="Pairs")
key = pd.read_csv("_key_do_not_open_before_labelling/E16a_pair_key.csv")
col = "same_resume (yes/no)"
lab = lambda s: s.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
d = key.merge(a1[["pair_id", col]].rename(columns={col: "a1"}), on="pair_id").merge(a2[["pair_id", col]].rename(columns={col: "a2"}), on="pair_id")
d["a1"], d["a2"] = lab(d.a1), lab(d.a2)
missing = int(d[["a1", "a2"]].isna().any(axis=1).sum())
if missing: sys.exit(f"{missing} pairs are not labelled yet by both annotators")
kappa = cohen_kappa_score(d.a1, d.a2); agree = float((d.a1 == d.a2).mean())
adj = None
for a in (a1, a2):
    if "adjudicated" in a.columns: adj = a[["pair_id", "adjudicated"]]
if adj is not None:
    d = d.merge(adj, on="pair_id", how="left"); d["gold"] = np.where(d.a1 == d.a2, d.a1, lab(d.adjudicated))
else:
    dis = int((d.a1 != d.a2).sum())
    if dis: sys.exit(f"{dis} disagreements: discuss them, add an 'adjudicated' column (yes/no) to annotator1's sheet, and re-run")
    d["gold"] = d.a1
w = None
if len(sys.argv) > 1:
    counts = json.load(open(sys.argv[1])); n_band = d.band.value_counts()
    d["w"] = d.band.map(lambda b: counts[b] / n_band[b])           # each sampled pair stands for this many candidate pairs
    w = d.w.values
DET = {"TF-IDF cosine >= 0.90 (ours)": d.tfidf_cosine >= 0.90, "character 5-gram cosine >= 0.90": d.char5_cosine >= 0.90,
       "word 5-gram Jaccard >= 0.50 (MinHash target)": d.word5_jaccard >= 0.50}
def prf(pred, gold, weight=None):
    weight = np.ones(len(gold)) if weight is None else weight
    tp = float(weight[(pred == 1) & (gold == 1)].sum()); fp = float(weight[(pred == 1) & (gold == 0)].sum()); fn = float(weight[(pred == 0) & (gold == 1)].sum())
    p = tp / (tp + fp) if tp + fp else float("nan"); r = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else float("nan")}
res = {"pairs": len(d), "cohen_kappa": round(float(kappa), 4), "raw_agreement": round(agree, 4), "gold_positive_share": round(float(d.gold.mean()), 4),
       "positives_by_band": d.groupby("band").gold.mean().round(3).to_dict(),
       "detectors_sample": {k: prf(v.astype(int).values, d.gold.values) for k, v in DET.items()}}
if w is not None: res["detectors_population_weighted"] = {k: prf(v.astype(int).values, d.gold.values, w) for k, v in DET.items()}
json.dump(res, open("E16a_annotation_results.json", "w"), indent=1); print(json.dumps(res, indent=1))
