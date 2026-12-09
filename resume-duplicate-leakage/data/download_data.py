"""Download the five public résumé corpora used by the benchmark and check them against the released benchmark.

usage: python download_data.py [out_dir]          (default: data/raw beside this script)

Writes the file names that code/run_full.py looks for:
  kaggle_updated_962.csv           Kaggle  gauravduttakiit/resume-dataset (UpdatedResumeDataSet.csv)
  livecareer.parquet               HF      opensporks/resumes (Resume/Resume.csv)
  resumeatlas.parquet              HF      ahmedheakl/resume-atlas
  inferenceprince.parquet          HF      InferencePrince555/Resume-Dataset
  synthetic_llm_azharali.parquet   HF      AzharAli05/Resume-Screening-Dataset

No résumé text is stored in this repository. After downloading, every document of the de-duplicated benchmark
(benchmark/benchmark_documents.csv: source, row id, MD5 of the normalised text) is looked up in the downloaded
files, so you can see whether the upstream corpora have changed since 2026-11-27.
"""
import os, re, sys, glob, shutil, hashlib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "raw")
os.makedirs(OUT, exist_ok=True)

HF = {"livecareer.parquet": ("opensporks/resumes", "Resume/Resume.csv"),
      "resumeatlas.parquet": ("ahmedheakl/resume-atlas", "train.csv"),
      "inferenceprince.parquet": ("InferencePrince555/Resume-Dataset", "updated_data_final_cleaned.csv"),
      "synthetic_llm_azharali.parquet": ("AzharAli05/Resume-Screening-Dataset", "dataset.csv")}


def get_hf(name, repo, path):
    from huggingface_hub import hf_hub_download
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        return
    d = pd.read_csv(hf_hub_download(repo, path, repo_type="dataset"))
    d.to_parquet(dst, index=False)
    print(f"{name}: {len(d):,} rows from {repo}/{path}")


def get_kaggle():
    dst = os.path.join(OUT, "kaggle_updated_962.csv")
    if os.path.exists(dst):
        return True
    try:
        import kagglehub
        root = kagglehub.dataset_download("gauravduttakiit/resume-dataset")
    except Exception as e:                       # the Kaggle API needs a (free) account token
        print(f"Kaggle download failed ({type(e).__name__}). Either put your Kaggle API token in ~/.kaggle/kaggle.json\n"
              f"(kaggle.com > Settings > API > Create New Token) and rerun, or download UpdatedResumeDataSet.csv from\n"
              f"https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset and save it as {dst}")
        return False
    src = glob.glob(os.path.join(root, "**", "UpdatedResumeDataSet.csv"), recursive=True)[0]
    shutil.copy(src, dst)
    print(f"kaggle_updated_962.csv: {len(pd.read_csv(dst)):,} rows")
    return True


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(t).lower())).strip()


def verify():
    bench = pd.read_csv(os.path.join(HERE, "..", "benchmark", "benchmark_documents.csv"))
    text = {"kaggle": pd.read_csv(os.path.join(OUT, "kaggle_updated_962.csv")).Resume,
            "livecareer": pd.read_parquet(os.path.join(OUT, "livecareer.parquet")).Resume_str,
            "resumeatlas": pd.read_parquet(os.path.join(OUT, "resumeatlas.parquet")).Text}
    ok = 0
    for b in bench.itertuples():
        col = text[b.source]
        if b.row_id < len(col) and hashlib.md5(norm(col.iloc[b.row_id]).encode()).hexdigest() == b.md5_normalised_text:
            ok += 1
    print(f"benchmark documents found unchanged: {ok:,} / {len(bench):,}")
    if ok != len(bench):
        print("Some upstream files differ from the versions used in the paper (downloaded 2026-11-27).")


if __name__ == "__main__":
    for name, (repo, path) in HF.items():
        get_hf(name, repo, path)
    if get_kaggle():
        verify()
