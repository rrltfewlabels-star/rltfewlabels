"""AttnCut adapted to score inputs, with learning rate and epoch chosen inside the labelled queries (implements p65_PREESPECIFICACION.md).

A second learned truncation model next to Choppy, under the protocol of p59_choppy_cv.py: same collections,
numbers of labelled queries, training sets, test queries and cross-validation folds.  The model follows the
description of Wu et al. (AAAI 2021) and the public re-implementation of Meng et al. (SIGIR 2024): a two-layer
bidirectional LSTM (128 units per direction), one Transformer encoder layer (256, four heads), a linear layer and
a softmax over the positions, trained with the reward-augmented likelihood, whose target is the softmax of the F1
of every cut divided by tau = 0.95.  The inputs are the four score-derived inputs given to Choppy (score, gap to
the next, drop from the top, local spread), not the document statistics of the original.  The code is written
here; none is copied from that repository.

Stages:
  smoke   training loss and validation F1 of one cell (HotpotQA, n = 100, seed 0, first fold); no test query is used
  train   everything, one JSON line per (collection, n, seed); resumable
  report  table of percent of oracle next to the rules and Choppy of p59, and the pre-specified summary

Usage: RR=minilm6 python p65_attncut_cv.py smoke|train|report [--device cuda]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STAGE = sys.argv[1]; DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"; RR = os.environ.get("RR", "minilm6")
sys.argv = [sys.argv[0], "train", "--device", DEVICE]
import p59_choppy_cv as c  # noqa: E402

b, FOLDS, SIZES = c.b, c.FOLDS, c.SIZES; HERE = Path(__file__).resolve().parent; LRS, TAU, BATCH = (1e-3, 1e-4, 3e-5), 0.95, 20
LOG = HERE / "out" / f"p65_attncut_cv_{RR}.jsonl"; P59 = HERE / "out" / f"p59_choppy_cv_{RR}.jsonl"


def model(n_inputs):
    import torch

    class AttnCut(torch.nn.Module):
        """Encoding layer (bidirectional LSTM), attention layer (Transformer encoder) and decision layer (softmax over positions)."""

        def __init__(self):
            super().__init__()
            self.encoding = torch.nn.LSTM(n_inputs, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
            self.attention = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(256, 4, dropout=0.1, batch_first=True), 1)
            self.decision = torch.nn.Linear(256, 1)

        def forward(self, x):
            return torch.log_softmax(self.decision(self.attention(self.encoding(x)[0])).squeeze(-1), -1)

    return AttnCut()


def run(X, C, Xev, Cev, seed, lr, trace=False):
    """Trains on (X, C) and returns the F1 on (Xev, Cev) at each checkpoint epoch (and the training loss when trace is set)."""
    import torch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE); q = torch.softmax(torch.tensor(C, dtype=torch.float32, device=DEVICE) / TAU, -1); xt = torch.tensor((Xev - mu) / sd, dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed); m = model(X.shape[-1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=lr); g = torch.Generator(device="cpu").manual_seed(seed); out, losses = {}, {}
    for ep in range(1, b.EPOCHS + 1):
        order = torch.randperm(len(x), generator=g).to(DEVICE); total = 0.0
        for i in range(0, len(x), BATCH):
            s = order[i:i + BATCH]; opt.zero_grad(); loss = -(m(x[s]) * q[s]).sum(-1).mean(); loss.backward(); opt.step(); total += float(loss.detach()) * len(s)
        if ep in b.CHECK:
            m.eval()
            with torch.no_grad():
                k = torch.cat([m(xt[i:i + 500]).argmax(-1) for i in range(0, len(xt), 500)]).cpu().numpy()
            out[ep] = float(Cev[np.arange(len(Cev)), k].mean()); losses[ep] = total / len(x); m.train()
    return (out, losses) if trace else out


def one(name, C, te, pool, V, X, n, seed):
    tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; r = {"collection": name, "n": n, "seed": seed, "oracle": float(C[te].max(1).mean()), "fixed": float(C[te, int(C[tr].mean(0).argmax())].mean())}
    for v in V:
        r[v] = float(b.cut(V[v][te], C[te], b.fit(V[v][tr], C[tr])).mean())
    fold = np.random.RandomState(seed).permutation(n) % FOLDS; val = {}
    for lr in LRS:
        ck = [run(X[tr[fold != f]], C[tr[fold != f]], X[tr[fold == f]], C[tr[fold == f]], seed, lr) for f in range(FOLDS)]; n_val = [(fold == f).sum() for f in range(FOLDS)]
        for ep in b.CHECK:
            val[(lr, ep)] = float(np.average([x[ep] for x in ck], weights=n_val))
    lr, ep = max(val, key=lambda x: (round(val[x], 9), -x[1], x[0])); test = {l: run(X[tr], C[tr], X[te], C[te], seed, l) for l in LRS}
    r.update({"attncut, original recipe": test[3e-5][b.EPOCHS], "attncut, cross-validated": test[lr][ep], "chosen lr": lr, "chosen epoch": ep, "validation": {f"{l}/{e}": x for (l, e), x in val.items()}, "test checkpoints": {f"{l}/{e}": x for l in LRS for e, x in test[l].items()}})
    return r


def smoke():
    _, name, S, C, te, pool, V, X = next(c.cells()); n, seed = 100, 0; tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; fold = np.random.RandomState(seed).permutation(n) % FOLDS
    print(f"smoke {name}, re-ranker {RR}, n={n}, seed={seed}, first fold ({(fold != 0).sum()} training and {(fold == 0).sum()} validation queries); no test query is used")
    for lr in LRS:
        t = time.time(); out, losses = run(X[tr[fold != 0]], C[tr[fold != 0]], X[tr[fold == 0]], C[tr[fold == 0]], seed, lr, trace=True)
        print(f"  lr {lr:g}: " + ", ".join(f"epoch {e} loss {losses[e]:.4f} validation F1 {out[e]:.4f}" for e in b.CHECK) + f"; {time.time() - t:.0f} s", flush=True)
    print(f"  loss of a uniform output: {np.log(b.N):.4f}")


def train():
    done = {(r["collection"], r["n"], r["seed"]) for r in map(json.loads, open(LOG))} if LOG.exists() else set()
    for _, name, S, C, te, pool, V, X in c.cells():
        print(f"{name}: {len(pool)} queries in the training pool", flush=True)
        for n in SIZES:
            for seed in b.SEEDS:
                if n > len(pool) or (name, n, seed) in done:
                    continue
                r = one(name, C, te, pool, V, X, n, seed)
                with open(LOG, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("  " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if k not in ("validation", "test checkpoints")), flush=True)


def report():
    import pandas as pd
    R = pd.DataFrame(map(json.loads, open(LOG))); Q = pd.DataFrame(map(json.loads, open(P59))); key = ["collection", "n", "seed"]; J = R.merge(Q[key + ["fixed", "margin", "choppy-shape, cross-validated"]], on=key, suffixes=("", " (p59)"))
    same = int(((J["fixed"] - J["fixed (p59)"]).abs() < 1e-12).sum() + 0); same_m = int(((J["margin"] - J["margin (p59)"]).abs() < 1e-12).sum())
    print(f"gate: {len(R)} cells; fixed depth equal to the value stored by p59 in {same} of {len(J)}, margin rule in {same_m} of {len(J)}")
    cols = ["fixed", "margin", "range", "choppy-shape, cross-validated", "attncut, original recipe", "attncut, cross-validated"]
    M = J.groupby(["collection", "n"], sort=False)[["oracle"] + cols].mean(); pct = 100 * M[cols].div(M["oracle"], axis=0); pct["runs"] = J.groupby(["collection", "n"], sort=False).size()
    print(f"percent of oracle F1 on {b.NTEST} held-out queries, re-ranker {RR}, mean of the training sets\n" + pct.round(1).to_string())
    full = pct.reset_index(); ncol = full["collection"].nunique(); macro = full[full["n"].isin([n for n in SIZES if (full["n"] == n).sum() == ncol])].groupby("n")[cols].mean(); print(f"\nmacro-average over the {ncol} collections\n" + macro.round(1).to_string())
    print("\nchosen recipes (learning rate / epoch: number of runs)"); print(R.groupby("n").apply(lambda g: dict(sorted(((f"{l:g}/{e}", int(x)) for (l, e), x in g.groupby(["chosen lr", "chosen epoch"]).size().items()), key=lambda x: -x[1]))).to_string())
    print("\nsmallest n at which AttnCut with the cross-validated recipe reaches the margin rule fitted with 10 queries; difference to the margin rule at each n")
    for name, g in list(full.groupby("collection", sort=False)) + [("macro-average", macro.reset_index())]:
        ref = float(g.loc[g["n"] == 10, "margin"].iloc[0]); hit = g.loc[g["attncut, cross-validated"] >= ref, "n"]
        print(f"  {name}: {int(hit.min()) if len(hit) else 'never'}; " + ", ".join(f"n={int(n)} {d:+.1f}" for n, d in zip(g["n"], g["attncut, cross-validated"] - g["margin"])))


if __name__ == "__main__":
    {"smoke": smoke, "train": train, "report": report}[STAGE]()
