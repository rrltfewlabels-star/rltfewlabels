"""Choppy with epoch and learning rate chosen by cross-validation inside the labelled queries (implements p59_PREESPECIFICACION.md).

Reuses the data loading, the inputs and the rule fitting of p51_choppy_label_curve.py and the model of
the replication artifact.  For every collection, number of labelled queries and training set of p51,
chooses the recipe on five folds of the labelled queries, retrains on all of them and evaluates on the
test queries.  The re-ranker is given by the environment variable RR (minilm6 or bgem3).

Stages:
  gate    one cell with the fixed recipe of p51, compared with the value p51 stored
  train   everything, one JSON line per (collection, n, seed); resumable
  report  table of percent of oracle and the pre-specified summary

Usage: RR=minilm6 python p59_choppy_cv.py gate|train|report [--device cuda]
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE = sys.argv[1]; DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"; RR = os.environ.get("RR", "minilm6")
sys.argv = [sys.argv[0], "train", "--device", DEVICE]
import p51_choppy_label_curve as b  # noqa: E402

HERE = Path(__file__).resolve().parent; SIZES, LRS, FOLDS = (10, 30, 100, 300), (1e-3, 1e-4), 5
LOG = HERE / "out" / f"p59_choppy_cv_{RR}.jsonl"; P51 = HERE / "out" / ("p51_choppy_label_curve.jsonl" if RR == "minilm6" else "p52_choppy_label_curve_bgem3.jsonl")


def run(CH, X, C, Xev, Cev, seed, lr):
    """Trains Choppy on (X, C) as p51 does, with the given learning rate, and returns the F1 on (Xev, Cev) at each checkpoint."""
    import torch
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE); c = torch.tensor(C, dtype=torch.float32, device=DEVICE); xt = torch.tensor((Xev - mu) / sd, dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed); m = CH.Choppy(X.shape[-1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=lr); g = torch.Generator(device="cpu").manual_seed(seed); out = {}
    for ep in range(1, b.EPOCHS + 1):
        order = torch.randperm(len(x), generator=g).to(DEVICE) if len(x) > b.BATCH else torch.arange(len(x), device=DEVICE)
        for i in range(0, len(x), b.BATCH):
            s = order[i:i + b.BATCH]; opt.zero_grad(); loss = -(m(x[s]) * c[s]).sum(-1).mean(); loss.backward(); opt.step()
        if ep in b.CHECK:
            m.eval()
            with torch.no_grad():
                k = torch.cat([m(xt[i:i + 500]).argmax(-1) for i in range(0, len(xt), 500)]).cpu().numpy()
            out[ep] = float(Cev[np.arange(len(Cev)), k].mean()); m.train()
    return out


def cells():
    spec = importlib.util.spec_from_file_location("choppy_orig", HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "experiments" / "choppy_cutoff_n18.py"); CH = importlib.util.module_from_spec(spec); spec.loader.exec_module(CH)
    for root, name in b.COLLECTIONS:
        S, C = b.load(b.H / root / ("out_minilm6" if RR == "minilm6" else "out_bgem3") / f"{name}_s1_candidates.csv"); perm = np.random.RandomState(0).permutation(len(S)); te, pool = perm[:b.NTEST], perm[b.NTEST:]
        yield CH, name, S, C, te, pool, b.views(S), b.shape(S)["choppy-shape"]


def one(CH, name, C, te, pool, V, X, n, seed):
    tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; r = {"collection": name, "n": n, "seed": seed, "oracle": float(C[te].max(1).mean()), "fixed": float(C[te, int(C[tr].mean(0).argmax())].mean())}
    for v in V:
        r[v] = float(b.cut(V[v][te], C[te], b.fit(V[v][tr], C[tr])).mean())
    fold = np.random.RandomState(seed).permutation(n) % FOLDS; val = {}
    for lr in LRS:
        ck = [run(CH, X[tr[fold != f]], C[tr[fold != f]], X[tr[fold == f]], C[tr[fold == f]], seed, lr) for f in range(FOLDS)]; n_val = [(fold == f).sum() for f in range(FOLDS)]
        for ep in b.CHECK:
            val[(lr, ep)] = float(np.average([c[ep] for c in ck], weights=n_val))
    lr, ep = max(val, key=lambda x: (round(val[x], 9), -x[1], x[0])); test = {l: run(CH, X[tr], C[tr], X[te], C[te], seed, l) for l in LRS}
    r.update({"choppy-shape, fixed recipe": test[1e-3][b.EPOCHS], "choppy-shape, cross-validated": test[lr][ep], "chosen lr": lr, "chosen epoch": ep, "validation": {f"{l}/{e}": x for (l, e), x in val.items()}, "test checkpoints": {f"{l}/{e}": x for l in LRS for e, x in test[l].items()}})
    return r


def gate():
    stored = {(r["collection"], r["n"], r["seed"]): r["choppy-shape"] for r in map(json.loads, open(P51))}
    CH, name, S, C, te, pool, V, X = next(cells())
    for n, seed in ((10, 0), (30, 1)):
        tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; got = run(CH, X[tr], C[tr], X[te], C[te], seed, 1e-3)[b.EPOCHS]
        print(f"gate {name} n={n} seed={seed}: this script {got:.6f} | stored by p51 {stored[(name, n, seed)]:.6f} | difference {got - stored[(name, n, seed)]:+.2e}", flush=True)


def train():
    done = {(r["collection"], r["n"], r["seed"]) for r in map(json.loads, open(LOG))} if LOG.exists() else set()
    for CH, name, S, C, te, pool, V, X in cells():
        print(f"{name}: {len(pool)} queries in the training pool", flush=True)
        for n in SIZES:
            for seed in b.SEEDS:
                if n > len(pool) or (name, n, seed) in done:
                    continue
                r = one(CH, name, C, te, pool, V, X, n, seed)
                with open(LOG, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if k not in ("validation", "test checkpoints")), flush=True)


def report():
    import pandas as pd
    R = pd.DataFrame(map(json.loads, open(LOG))); cols = ["fixed", "margin", "range", "choppy-shape, fixed recipe", "choppy-shape, cross-validated"]
    M = R.groupby(["collection", "n"], sort=False)[["oracle"] + cols].mean(); pct = 100 * M[cols].div(M["oracle"], axis=0); pct["runs"] = R.groupby(["collection", "n"], sort=False).size()
    print(f"percent of oracle F1 on {b.NTEST} held-out queries, re-ranker {RR}, mean of the training sets\n" + pct.round(1).to_string())
    full = pct.reset_index(); ncol = full["collection"].nunique(); macro = full[full["n"].isin([n for n in SIZES if (full["n"] == n).sum() == ncol])].groupby("n")[cols].mean(); print(f"\nmacro-average over the {ncol} collections\n" + macro.round(1).to_string())
    print("\nchosen recipes (learning rate / epoch: number of runs)"); print(R.groupby("n").apply(lambda g: dict(sorted(((f"{l:g}/{e}", int(c)) for (l, e), c in g.groupby(["chosen lr", "chosen epoch"]).size().items()), key=lambda x: -x[1]))).to_string())
    print("\nsmallest n at which Choppy with the cross-validated recipe reaches the margin rule fitted with 10 queries; difference to the margin rule at each n")
    for name, g in list(full.groupby("collection", sort=False)) + [("macro-average", macro.reset_index())]:
        ref = float(g.loc[g["n"] == 10, "margin"].iloc[0]); hit = g.loc[g["choppy-shape, cross-validated"] >= ref, "n"]
        print(f"  {name}: {int(hit.min()) if len(hit) else 'never'}; " + ", ".join(f"n={int(n)} {d:+.1f}" for n, d in zip(g["n"], g["choppy-shape, cross-validated"] - g["margin"])))


if __name__ == "__main__":
    {"gate": gate, "train": train, "report": report}[STAGE]()
