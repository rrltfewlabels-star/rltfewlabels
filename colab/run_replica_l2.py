"""Independent replication of the BERT runs (seed 1) of the Cohen et al. re-evaluation.

For each architecture in REPLICA_KEYS (default "l2"; "l2,l4" for both), trains the deterministic
model D and the Concrete Dropout model B from scratch with the original training script, imported
unchanged, scores the TREC DL 2019 pool, runs the original analysis, and prints the new numbers next
to the published ones. The published result folders are copied to ``_published/`` first, because
the original code writes to the same folder names.

Usage (inside the repository root, after the data stages of run_stage_n16.sh): python run_replica_l2.py
Outside Colab, set REPO_DIR to the repository root (the original script defaults to /content/bc-rag-app).
"""
import json, os, shutil, subprocess, sys, time, traceback

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.argv = [sys.argv[0]] + (["--repo", os.environ["REPO_DIR"]] if os.environ.get("REPO_DIR") else [])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logged_training  # noqa: E402

R = logged_training.load()   # original training script; saves intermediate checkpoints when SAVE_EVERY > 0

KEYS = [k.strip() for k in os.environ.get("REPLICA_KEYS", "l2").split(",") if k.strip()]
SEEDS = [int(s) for s in os.environ.get("REPLICA_SEEDS", "1").split(",") if s.strip()]


def sfx(seed):
    """Folder suffix used by the artifact: none for seed 1, ``-s<n>`` for the others."""
    return "" if seed == 1 else f"-s{seed}"
PUB = R.OUT / "_published"
PUBLISHED_RANGE = {"l2": "0.590 to 0.596 (5 seeds, B-vs-D)", "l4": "0.601 to 0.603 (5 seeds, B-self)"}


def keep_published(names):
    for name in names:
        src, dst = R.OUT / name, PUB / name
        if src.exists() and not dst.exists():
            PUB.mkdir(exist_ok=True)
            (shutil.copytree if src.is_dir() else shutil.copy)(src, dst)


def summary(d):
    nd = pd.read_csv(d / "ndcg_trecdl19.csv").set_index("ranking")
    var = [i for i in nd.index if i.startswith(("cvar_", "gauss_"))]
    lit = pd.read_csv(d / "erce_trecdl19.csv").set_index("variant")["erce"]
    tmp = pd.read_csv(d / "erce_trecdl19_temperature.csv").set_index("variant")
    return {"nDCG@200 det": nd.loc["ce_deterministic", "ndcg@200"], "nDCG@200 mu": nd.loc["ce_mu", "ndcg@200"],
            "C1 p (mu vs det)": nd.loc["ce_mu", "ttest_p@200_vs_ce_deterministic"],
            "C2 max delta": nd.loc[var, "d_ndcg@200_vs_ce_deterministic"].max(),
            "C2 max CI upper": nd.loc[var, "ci_high@200_vs_ce_deterministic"].max(),
            "ERCE det": lit["deterministic"], "ERCE mc": lit["mc"],
            "ERCE det+T": tmp.loc["deterministic_T", "erce_mean"], "ERCE mc+T": tmp.loc["mc_T", "erce_mean"],
            "T det": tmp.loc["deterministic_T", "temperature_mean"], "T mc": tmp.loc["mc_T", "temperature_mean"]}


def compare(key, names, metaB, suf=""):
    out = {}
    for name in names:
        new, old = summary(R.OUT / name), summary(PUB / name)
        tab = pd.DataFrame({"published": old, "replica": new}); tab["diff"] = tab["replica"] - tab["published"]
        c_new = pd.read_csv(R.OUT / name / "trecdl19_crossenc_candidates.csv")
        c_old = pd.read_csv(PUB / name / "trecdl19_crossenc_candidates.csv")
        rho = {c: float(spearmanr(c_new[c], c_old[c]).statistic) for c in ("ce_deterministic", "ce_mu", "ce_sigma")}
        print(f"\n===== {name} =====\n{tab.round(4).to_string()}\nSpearman(replica, published) per document: "
              f"{json.dumps({k: round(v, 4) for k, v in rho.items()})}", flush=True)
        out[name] = {"table": tab.to_dict(), "spearman": rho}
    dev_file = R.OUT / f"replica_msmarco_dev_{key}{suf}.json"
    dev_new = json.load(open(dev_file))["models"] if dev_file.exists() else {}
    dev_old = json.load(open(PUB / "n16_msmarco_dev.json"))["models"]
    print("\n===== MS MARCO dev, MRR@10 (6,980 queries) =====" + ("" if dev_new else " not run"))
    for tag in dev_new:
        print(f"  {tag}: published {json.dumps(dev_old.get(tag))} | replica {json.dumps(dev_new[tag])}")
    print(f"\nPublished nDCG@200 range for BERT-{key.upper()}: {PUBLISHED_RANGE.get(key)}")
    print("Replica learned dropout rates:", metaB.get("dropout_rates_learned"), flush=True)
    out["msmarco_dev"] = {"published": dev_old, "replica": dev_new}
    json.dump(out, open(R.OUT / f"replica_{key}{suf}_summary.json", "w"), indent=2, default=float)


pd.set_option("display.width", 200)
t0 = time.time()
keep_published([f"cohen-bert-{k}-{kind}{sfx(s)}" for k in KEYS for s in SEEDS for kind in ("B-vs-D", "B-self")] + ["n16_msmarco_dev.json", "n16_training"])
cand, pairs = R.trec_pool()          # asserts that the regenerated BM25 pool equals the published one
table = R.triples_table()
R.log("REPLICA start | keys", KEYS, "| seeds", SEEDS, "| GPU:", R.torch.cuda.get_device_name(0) if R.DEV == "cuda" else "cpu",
      "| torch", R.torch.__version__)
# What actually took effect at run time (not what was requested): read back from the library and the loaded module.
flags = {"deterministic_algorithms_enabled": bool(R.torch.are_deterministic_algorithms_enabled()),
         "cudnn_benchmark": bool(R.torch.backends.cudnn.benchmark), "bf16_encoder": bool(R.AMP),
         "save_every_steps": int(getattr(R, "SAVE_EVERY", 0)), "training_script_patched_in_memory": bool(R.LOGGED_TRAINING),
         "steps": int(R.STEPS), "batch": int(R.BATCH), "T_MC": int(R.T_MC), "workers": int(R.WORKERS),
         "torch": R.torch.__version__, "gpu": R.torch.cuda.get_device_name(0) if R.DEV == "cuda" else "cpu"}
json.dump(flags, open(R.OUT / "replica_runtime_flags.json", "w"), indent=1)
R.log("REPLICA runtime flags", json.dumps(flags))
env = {**os.environ, "OMP_NUM_THREADS": "2"}
for key, SEED in [(k, s) for k in KEYS for s in SEEDS]:
    suf = sfx(SEED)
    names = [f"cohen-bert-{key}-B-vs-D{suf}", f"cohen-bert-{key}-B-self{suf}"]
    mD, metaD = R.train(key, "D", SEED, table)
    detD, _ = R.score(mD, pairs)
    mB, metaB = R.train(key, "B", SEED, table)
    detB, sB = R.score(mB, pairs, T=R.T_MC, seed=11)
    base = {"source": "replica", "seed": SEED, "D": metaD, "B": metaB, "T_MC": R.T_MC}
    procs = []
    for name, det, col in [(names[0], detD, "D"), (names[1], detB, "B without sampling")]:
        d = R.write_dir(name, cand, det, sB, R.T_MC, {**base, "deterministic_column": col})
        procs.append((d, subprocess.Popen([sys.executable, "-u", "analyze_n15_trecdl.py", "--dir", str(d), "--T", str(R.T_MC),
                                           "--model", name], stdout=open(d / "analyze_n15.log", "w"),
                                          stderr=subprocess.STDOUT, env=env)))
    R.log(f"REPLICA {key}{suf}: models trained and TREC pool scored; checkpoints, samples and candidates are on disk")
    try:
        dev_json = R.OUT / "n16_msmarco_dev.json"
        before = dev_json.stat().st_mtime if dev_json.exists() else 0.0
        R.msmarco_dev({f"bert-{key}-D": (mD, 0), f"bert-{key}-B": (mB, R.T_MC)})
        if dev_json.exists() and dev_json.stat().st_mtime > before:      # only a file written by this run counts
            shutil.copy(dev_json, R.OUT / f"replica_msmarco_dev_{key}{suf}.json")
        else:
            R.log(f"REPLICA {key}{suf}: MS MARCO dev step was skipped; no replica numbers for it")
    except Exception:
        R.log(f"REPLICA {key}{suf}: MS MARCO dev step failed (training results are not affected)"); traceback.print_exc()
    del mD, mB
    if R.DEV == "cuda":
        R.torch.cuda.empty_cache()
    for d, p in procs:
        rc = p.wait(); R.log(f"REPLICA analysis {d.name}: exit {rc}")
    try:
        compare(key, names, metaB, suf)
    except Exception:
        R.log(f"REPLICA {key}{suf}: comparison table failed (results are on disk)"); traceback.print_exc()
    R.log(f"REPLICA {key}{suf} done", round((time.time() - t0) / 60, 1), "min")
if R.LOGGED_TRAINING:
    rc = subprocess.run([sys.executable, "-u", "eval_checkpoints.py"], env={**os.environ, "REPLICA_KEYS": ",".join(KEYS), "REPLICA_SEEDS": ",".join(map(str, SEEDS))}).returncode
    R.log("REPLICA quality curves from intermediate checkpoints: exit", rc)
R.log("REPLICA end", round((time.time() - t0) / 60, 1), "min")
