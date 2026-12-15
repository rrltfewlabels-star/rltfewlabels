"""Truncation without labels in the target collection: everything fitted on TREC DL (descriptive).

The confirmations compare rules calibrated with ten labelled queries of the target collection, which a
learned truncation model cannot use.  Here nothing is fitted on the target: fixed depth, the raw
threshold, the margin and the range threshold are fitted on the 95 TREC DL 2019 and 2020 queries, and
Choppy (the original implementation, on the deterministic score and on score-shape features) is trained
on the same queries; all are then applied unchanged to the 37 collections of the three confirmation
sets, next to the two rules that need no fitting (largest gap, Adaptive-k).  BERT-L2, seed 1; Choppy is
trained with five seeds and its F1 averaged.  R = relevant passages among the 200 candidates.

Usage: python p44_zero_label_transfer.py [--device cuda]
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; H = Path.home() / "replica_cohen"; N, WINDOW, EPOCHS = 200, 5, 300
ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); A = ap.parse_args()
spec = importlib.util.spec_from_file_location("choppy_orig", HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "experiments" / "choppy_cutoff_n18.py")
CH = importlib.util.module_from_spec(spec); spec.loader.exec_module(CH)
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]


def load(path, rel):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C = [], []
    for _, g in cand.groupby("query_id", sort=False):
        if len(g) != N:
            continue
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= rel).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum()))
    return np.stack(S), np.stack(C)


def shape(S):
    """Inputs of Choppy: the score alone (D) and score, gap to the next, drop from the top, local spread (DSHAPE)."""
    gap = np.concatenate([S[:, :-1] - S[:, 1:], np.zeros((len(S), 1))], 1)
    local = np.stack([S[:, max(0, i - WINDOW): i + WINDOW + 1].std(1) for i in range(N)], 1)
    return {"choppy-D": S[:, :, None], "choppy-shape": np.stack([S, gap, S[:, :1] - S, local], 2)}


def fit(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1); return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def views(S):
    return {"raw": S, "margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}


def train(X, C, seed):
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=A.device); c = torch.tensor(C, dtype=torch.float32, device=A.device)
    torch.manual_seed(seed); m = CH.Choppy(X.shape[-1]).to(A.device); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(EPOCHS):
        opt.zero_grad(); loss = -(m(x) * c).sum(-1).mean(); loss.backward(); opt.step()
    return m.eval(), mu, sd


def predict(model, X):
    m, mu, sd = model; out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(m(torch.tensor((X[i:i + 256] - mu) / sd, dtype=torch.float32, device=A.device)).argmax(-1).cpu().numpy())
    return np.concatenate(out)


S19, C19 = load(H / "extras" / "bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", 2); S20, C20 = load(H / "extras" / "bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", 2)
Sd, Cd = np.concatenate([S19, S20]), np.concatenate([C19, C20]); Vd = views(Sd); par = {r: fit(Vd[r], Cd) for r in Vd}; kfix = int(Cd.mean(0).argmax()); Xd = shape(Sd)
models = {v: [train(Xd[v], Cd, s) for s in range(5)] for v in Xd}
print(f"fitted on TREC DL ({len(Sd)} queries): fixed depth {kfix + 1}, raw threshold {par['raw']:.3f}, margin {-par['margin']:.3f}, range {-par['range']:.3f}; Choppy trained with 5 seeds, {EPOCHS} epochs", flush=True)
rows = []
for conf, root, prefix in SETS:
    for path in sorted((H / root / "out").glob("*_s1_candidates.csv")):
        name = path.name.split("_s1_")[0]; S, C = load(path, 1); nq = len(S); idx = np.arange(nq); V = views(S); X = shape(S); g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
        r = {"conf": conf, "unit": prefix.rstrip("-") if prefix and name.startswith(prefix) else name, "collection": name, "oracle": C.max(1).mean(), "fixed (DL)": C[:, kfix].mean(), "maxgap": C[idx, g].mean(), "adaptive-k": C[idx, np.minimum(g + 5, N - 1)].mean()}
        for v in V:
            r[f"{v} (DL)"] = C[idx, np.maximum((V[v] >= par[v]).sum(1), 1) - 1].mean()
        for v in X:
            r[f"{v} (DL)"] = np.mean([C[idx, predict(m, X[v])].mean() for m in models[v]])
        rows.append(r); print("  done", name, flush=True)
R = pd.DataFrame(rows); cols = [c for c in R.columns if c not in ("conf", "unit", "collection", "oracle")]
u = R.groupby(["conf", "unit"], sort=False)[["oracle"] + cols].mean(); pct = 100 * u[cols].div(u["oracle"], axis=0); R.to_csv(HERE / "out" / "p44_zero_label_transfer.csv", index=False)
print("\npercent of oracle F1 per unit, nothing fitted on the target collection (BERT-L2)\n" + pct.round(1).to_string())
print("macro-average: " + ", ".join(f"{c} {v:.1f}" for c, v in pct.mean().items()))
print("units where each rule is best: " + ", ".join(f"{c} {int((pct.idxmax(1) == c).sum())}" for c in cols))
for a, b in (("margin (DL)", "choppy-shape (DL)"), ("margin (DL)", "choppy-D (DL)"), ("margin (DL)", "fixed (DL)"), ("margin (DL)", "maxgap"), ("range (DL)", "margin (DL)"), ("choppy-shape (DL)", "fixed (DL)")):
    d = u[a] - u[b]; print(f"  {a} - {b}: mean {d.mean():+.4f} F1, positive in {(d > 0).sum()}/{len(d)} units")
