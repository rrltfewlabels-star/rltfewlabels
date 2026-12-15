"""Quality of the model along training, measured on the intermediate checkpoints.

For every saved checkpoint of the deterministic model D and the Concrete Dropout model B, scores
the TREC DL 2019 pool and the first 1,000 MS MARCO dev queries and records ranking quality; for B
it also records calibration (ERCE with and without temperature), the learned dropout rates, and how
much of the uncertainty is predictable from the score. One row per (model, step) is written to
``results/ecir/trecdl19/replica_training_quality_<arch>.csv``.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0]] + (["--repo", os.environ["REPO_DIR"]] if os.environ.get("REPO_DIR") else [])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_n16_cohen_head as R  # noqa: E402
import extras_after_replica as X  # noqa: E402

torch = R.torch
cand, pairs = R.trec_pool()
qrels = X.load_qrels(R.OUT / "trecdl19_qrels.csv")
dev = R.dev_subset(int(os.environ.get("DEV_CHECK_N", 1000)))
keep = ["ndcg200_det", "ndcg200_mu", "c1_p_mu_vs_det", "c2_max_delta", "erce_det_judged", "erce_mc_judged", "det_T_judged",
        "mc_T_judged", "T_det_judged", "T_mc_judged", "auroc_margin_judged", "auroc_ratio_judged", "auroc_sigma_only_judged",
        "r2_sigma_given_mu", "r2_skew_given_mu", "r2_entropy_given_mu"]
SEEDS = [int(s) for s in os.environ.get("REPLICA_SEEDS", "1").split(",") if s.strip()]
for key, seed in [(k.strip(), s) for k in os.environ.get("REPLICA_KEYS", "l2").split(",") if k.strip() for s in SEEDS]:
    rows = []; suf = "" if seed == 1 else f"-s{seed}"
    for kind in ("D", "B"):
        tag = f"bert-{key}-{kind}-s{seed}"
        files = sorted((R.CKPT / "intermediate").glob(f"{tag}-step*.pt"))
        steps = [int(f.stem.split("step")[1]) for f in files]
        if (R.CKPT / f"{tag}.pt").exists() and R.STEPS not in steps:
            files.append(R.CKPT / f"{tag}.pt"); steps.append(R.STEPS)
        for step, f in zip(steps, files):
            model = R.build(key, kind, seed, R.STEPS * R.BATCH)
            model.load_state_dict(torch.load(f, map_location=R.DEV)); model.eval()
            det, S = R.score(model, pairs, T=R.T_MC if kind == "B" else 0, seed=11)
            row = {"model": tag, "step": step, "dropout_rates": str(model.head.dropout_rates())}
            if dev is not None:
                c, pp = dev; d2, _ = R.score(model, pp)
                row["dev_mrr10_first1000"] = float(R.mrr_at(c, d2, 10).mean())
            if kind == "B":
                cc = cand.copy(); cc["ce_deterministic"] = det; cc["ce_mu"] = S.mean(0); cc["ce_sigma"] = S.std(0, ddof=1)
                res, _ = X.analyse(cc, qrels, S)
                row.update({k: res[k] for k in keep if k in res}); row["sigma_median"] = float(np.median(cc["ce_sigma"]))
            else:
                row["ndcg200_det"] = float(X.ndcg_at(cand.assign(ce_deterministic=det), det, qrels).mean())
            rows.append(row); del model
            R.log("QUALITY", tag, "step", step, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("model", "step")})
            pd.DataFrame(rows).to_csv(R.OUT / f"replica_training_quality_{key}{suf}.csv", index=False)
    if rows:
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
