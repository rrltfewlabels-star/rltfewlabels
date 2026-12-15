"""Learned truncation against few-label rules as the number of labelled queries grows (implements p51_PREESPECIFICACION.md).

On five collections with thousands of labelled queries, Choppy (architecture and loss of the
replication artifact) is trained on n = 10 ... 3 000 queries of the target collection and compared, on
1 000 held-out queries, with fixed depth and the margin and range thresholds fitted on the same n
queries.  Re-ranker MiniLM-L6; R = relevant passages among the 200 candidates.

Stages:
  train   trains and evaluates everything, one JSON line per (collection, n, seed); resumable
  report  tables of percent of oracle and the two pre-specified summaries

Usage: python p51_choppy_label_curve.py train|report [--device cuda]
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; H = Path.home() / "replica_cohen"; N, WINDOW, EPOCHS, BATCH, NTEST = 200, 5, 300, 256, 1000
SIZES, SEEDS, CHECK = (10, 30, 100, 300, 1000, 3000), range(5), (25, 50, 100, 200, 300)
COLLECTIONS = [("ood2", "hotpotqa"), ("ood2", "nq"), ("ood3", "fever"), ("ood3", "quora"), ("ood3", "cqadupstack-tex")]
ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--device", default="cpu"); ap.add_argument("--smoke", action="store_true"); A = ap.parse_args()
LOG = HERE / "out" / ("p51_smoke.jsonl" if A.smoke else "p51_choppy_label_curve.jsonl")


def load(path):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        if len(g) != N:
            continue
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            S.append(det[o]); C.append(2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum()))
    return np.stack(S), np.stack(C)


def shape(S):
    """Inputs of Choppy: the score alone (D) and score, gap to the next, drop from the top, local spread (shape)."""
    gap = np.concatenate([S[:, :-1] - S[:, 1:], np.zeros((len(S), 1))], 1)
    local = np.stack([S[:, max(0, i - WINDOW): i + WINDOW + 1].std(1) for i in range(N)], 1)
    return {"choppy-D": S[:, :, None], "choppy-shape": np.stack([S, gap, S[:, :1] - S, local], 2)}


def views(S):
    return {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}


def cut(V, C, t):
    return C[np.arange(len(V)), np.maximum((V >= t).sum(1), 1) - 1]


def fit(V, C):
    """Threshold with the best mean F1: exact up to 100 queries, a grid of 1 500 quantiles above."""
    if len(V) <= 100:
        T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1); return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]
    grid = np.quantile(V, np.linspace(0.5, 1.0, 1500)); return grid[int(np.argmax([cut(V, C, t).mean() for t in grid]))]


def train_eval(CH, X, C, Xte, Cte, seed):
    """Trains Choppy and returns the test F1 after each checkpoint epoch."""
    import torch
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8; dev = A.device
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev); c = torch.tensor(C, dtype=torch.float32, device=dev); xt = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=dev)
    torch.manual_seed(seed); m = CH.Choppy(X.shape[-1]).to(dev); opt = torch.optim.Adam(m.parameters(), lr=1e-3); g = torch.Generator(device="cpu").manual_seed(seed); out = {}
    for ep in range(1, EPOCHS + 1):
        order = torch.randperm(len(x), generator=g).to(dev) if len(x) > BATCH else torch.arange(len(x), device=dev)
        for i in range(0, len(x), BATCH):
            b = order[i:i + BATCH]; opt.zero_grad(); loss = -(m(x[b]) * c[b]).sum(-1).mean(); loss.backward(); opt.step()
        if ep in CHECK:
            m.eval()
            with torch.no_grad():
                k = torch.cat([m(xt[i:i + 500]).argmax(-1) for i in range(0, len(xt), 500)]).cpu().numpy()
            out[ep] = float(Cte[np.arange(len(Cte)), k].mean()); m.train()
    return out


def train():
    spec = importlib.util.spec_from_file_location("choppy_orig", HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "experiments" / "choppy_cutoff_n18.py"); CH = importlib.util.module_from_spec(spec); spec.loader.exec_module(CH)
    done = {(r["collection"], r["n"], r["seed"]) for r in map(json.loads, open(LOG))} if LOG.exists() else set()
    for root, name in COLLECTIONS[:1] if A.smoke else COLLECTIONS:
        S, C = load(H / root / "out_minilm6" / f"{name}_s1_candidates.csv"); perm = np.random.RandomState(0).permutation(len(S)); te, pool = perm[:NTEST], perm[NTEST:]; Vall, Xall = views(S), shape(S)
        print(f"{name}: {len(S)} queries with a relevant candidate, {len(pool)} in the training pool, oracle on test {C[te].max(1).mean():.4f}", flush=True)
        for n in (10, 300) if A.smoke else SIZES:
            for seed in (0,) if A.smoke else SEEDS:
                if n > len(pool) or (name, n, seed) in done:
                    continue
                tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; r = {"collection": name, "n": n, "seed": seed, "oracle": float(C[te].max(1).mean()), "fixed": float(C[te, int(C[tr].mean(0).argmax())].mean())}
                for v in Vall:
                    r[v] = float(cut(Vall[v][te], C[te], fit(Vall[v][tr], C[tr])).mean())
                for v in Xall:
                    ck = train_eval(CH, Xall[v][tr], C[tr], Xall[v][te], C[te], seed); r[v] = ck[EPOCHS]; r[v + " (best epoch)"] = max(ck.values()); r[v + " checkpoints"] = ck
                with open(LOG, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if "checkpoints" not in k), flush=True)


def report():
    R = pd.DataFrame(map(json.loads, open(LOG))); cols = ["fixed", "margin", "range", "choppy-D", "choppy-shape", "choppy-D (best epoch)", "choppy-shape (best epoch)"]
    M = R.groupby(["collection", "n"], sort=False)[["oracle"] + cols].mean(); pct = 100 * M[cols].div(M["oracle"], axis=0); print(f"percent of oracle F1 on {NTEST} held-out queries, MiniLM-L6, mean of {R['seed'].nunique()} training sets\n" + pct.round(1).to_string())
    full = pct.reset_index(); common = full[full["n"].isin([n for n in SIZES if (full["n"] == n).sum() == len(COLLECTIONS)])]; macro = common.groupby("n")[cols].mean(); print("\nmacro-average over the five collections (sizes available in all)\n" + macro.round(1).to_string())
    print("\nsmallest n at which the learned model reaches the margin rule fitted with 10 queries")
    for who in ("choppy-shape", "choppy-shape (best epoch)", "choppy-D", "choppy-D (best epoch)"):
        parts = []
        for name, g in list(full.groupby("collection", sort=False)) + [("macro-average", macro.reset_index())]:
            ref = float(g.loc[g["n"] == 10, "margin"].iloc[0]); hit = g.loc[g[who] >= ref, "n"]; parts.append(f"{name} {int(hit.min()) if len(hit) else 'never'}")
        print(f"  {who}: " + ", ".join(parts))


if __name__ == "__main__":
    {"train": train, "report": report}[A.stage]()
