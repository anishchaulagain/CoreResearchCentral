"""Multi-seed fine-tuning for the revision (runs inside the Kaggle session, from /kaggle/working/dup_rev).
Same data, same 5 folds and same config as the seed-42 runs; only the training seed changes (init, shuffling, dropout).
Each finished fold is saved as an .npz checkpoint and skipped on restart, so the job is resumable."""
import os, json, pickle, subprocess
W = "/kaggle/working/dup_rev"; os.chdir(W)
SEEDS = [13, 7, 42]   # 42 is re-run last so all three seeds come from the same library versions
MODELS = ["distilroberta-base", "bert-base-uncased"]
jobs = [(m, fi) for fi in range(5) for m in (MODELS if fi % 2 == 0 else MODELS[::-1])]
plan = []                                     # (shared.pkl, outdir) in run order: clean then dirty, per seed
for s in SEEDS:
    for prot in ("clean", "dirty"):
        S = pickle.load(open(f"{W}/{prot}_shared.pkl", "rb")); assert S["cfg"]["seed"] == 42
        S["cfg"] = dict(S["cfg"], seed=s); out = f"{W}/ft_{prot}_seed{s}"; os.makedirs(out, exist_ok=True)
        pkl = f"{out}/shared.pkl"
        if not os.path.exists(pkl): pickle.dump(S, open(pkl, "wb"))
        plan.append((pkl, out))
for g in range(2):                            # one sequential chain of workers per GPU
    cmds = [f'python -u {W}/ft_worker.py {pkl} \'{json.dumps(jobs[g::2])}\' {out} >> {out}/worker_gpu{g}.log 2>&1' for pkl, out in plan]
    open(f"{W}/chain_gpu{g}.sh", "w").write("\n".join(cmds) + f"\necho ALL_DONE >> {W}/chain_gpu{g}.done\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), TOKENIZERS_PARALLELISM="false")
    subprocess.Popen(["nohup", "bash", f"{W}/chain_gpu{g}.sh"], stdout=open(f"{W}/chain_gpu{g}.out", "w"),
                     stderr=subprocess.STDOUT, env=env, start_new_session=True)
print("launched", len(plan), "runs x", len(jobs), "fold-jobs; seeds", SEEDS)
