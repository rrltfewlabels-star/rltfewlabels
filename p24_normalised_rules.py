"""Screening of scale-normalised cut-off statistics on thirteen collections (exploratory).

The drop from the top score is invariant to a per-query shift of the scores but not to their scale,
and its best threshold differs between collections.  This script screens statistics that are also
scale-free (the drop divided by a per-query spread) or probability-like (the softmax mass of the
list), plus cuts by expected F1 after a calibration fitted on the labelled queries.  Two protocols:
``few``: the single parameter is fitted on 10 labelled queries of the collection (100 draws);
``transfer``: it is fitted on the other twelve collections (equal weight) and applied unchanged.
All thirteen collections have been used for exploration before; a variant chosen here has to be
confirmed on collections that were not.

Usage: python p24_normalised_rules.py [--scores l2|l4|minilm6|bgebase]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ap = argparse.ArgumentParser(); ap.add_argument("--scores", default="l2"); ap.add_argument("--draws", type=int, default=100)
A = ap.parse_args()
H = Path.home() / "replica_cohen"; N, NLAB = 200, 10
OOD = ["trec-covid", "scifact", "nfcorpus", "fiqa", "dbpedia-entity"]; OOD2 = ["arguana", "scidocs", "webis-touche2020", "climate-fever", "nq", "hotpotqa"]
QDL = {"dl19": H / "bc-rag-app/results/ecir/trecdl19/trecdl19_qrels.csv", "dl20": H / "bc-rag-app/results/ecir/trecdl20/bm25_pool/dl20_qrels.csv"}


def path(name):
    t = A.scores
    if name in QDL:
        return (H / "extras" / f"bert-{t}_{name}_B_head-only_Cohen_detD_candidates.csv" if t in ("l2", "l4") else H / "dl" / f"out_{t}" / f"{name}_s1_candidates.csv"), QDL[name], 2
    root = H / ("ood" if name in OOD else "ood2")
    return root / ("out" if t == "l2" else f"out_{t}") / f"{name}_s1_candidates.csv", root / "pools" / name / "qrels.csv", 1


def load(name):
    """Scores in ranked order and F1 of every cut (R = relevant passages among the candidates)."""
    cp, _, rel = path(name); cand = pd.read_csv(cp, dtype={"query_id": str, "doc_name": str}); S, C, Y = [], [], []
    for _, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= rel).astype(float)
        if y.sum() == 0:
            continue
        hits = np.cumsum(y); S.append(det[o]); Y.append(y); C.append(np.where(hits > 0, 2 * hits / (np.arange(1, N + 1) + y.sum()), 0.0))
    return np.stack(S), np.stack(C), np.stack(Y)


def stats(S):
    """Per-passage statistics, non-increasing along the list; a rule keeps the passages with statistic >= threshold."""
    d = S[:, :1] - S; eps = 1e-8; out = {"raw": S, "drop": -d}
    out["drop/range"] = -d / (d[:, -1:] + eps); out["drop/sd200"] = -d / (S.std(1, keepdims=True) + eps)
    out["drop/sd50"] = -d / (S[:, :50].std(1, keepdims=True) + eps); out["drop/median"] = -d / (S[:, :1] - np.median(S, 1, keepdims=True) + eps)
    out["drop/d10"] = -d / (d[:, 9:10] + eps); out["drop/d20"] = -d / (d[:, 19:20] + eps)
    for T in (1, 2, 4):
        p = np.exp((S - S[:, :1]) / T); p /= p.sum(1, keepdims=True); out[f"top-p(T={T})"] = -(np.cumsum(p, 1) - p)
    return out


def counts(V, t):
    return np.maximum((V >= t).sum(1), 1)


def fit(V, C, grid=None):
    T = np.unique(V)[::-1] if grid is None else grid
    k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def ef1_cut(p):
    return (2 * np.cumsum(p, 1) / (np.arange(1, N + 1)[None] + p.sum(1, keepdims=True))).argmax(1)


names = ["dl19", "dl20"] + OOD + OOD2; D = {}
for nme in names:
    S, C, Y = load(nme); D[nme] = (S, C, Y, stats(S)); print(f"{nme}: {len(S)} queries", flush=True)
VS = list(next(iter(D.values()))[3]); res_few, res_tr = {}, {}
for nme, (S, C, Y, V) in D.items():
    nq = len(S); idx = np.arange(nq); g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1); orc = C.max(1).mean()
    r = {"maxgap": C[idx, g].mean(), "adaptive-k": C[idx, np.minimum(g + 5, N - 1)].mean()}
    acc = {v: [] for v in VS + ["fixed", "ef1(raw)", "ef1(drop)"]}; o2 = []
    for dr in range(A.draws):
        perm = np.random.RandomState(dr).permutation(nq); tr, te = perm[:NLAB], perm[NLAB:]; ti = np.arange(len(te)); o2.append(C[te].max(1).mean())
        acc["fixed"].append(C[te, C[tr].mean(0).argmax()].mean())
        for v in VS:
            acc[v].append(C[te, counts(V[v][te], fit(V[v][tr], C[tr])) - 1].mean())
        for lab, v in (("ef1(raw)", "raw"), ("ef1(drop)", "drop")):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(V[v][tr].ravel(), Y[tr].ravel())
            acc[lab].append(C[te][ti, ef1_cut(iso.predict(V[v][te].ravel()).reshape(len(te), N))].mean())
    res_few[nme] = {**{k: 100 * v / orc for k, v in r.items()}, **{k: 100 * np.mean(v) / np.mean(o2) for k, v in acc.items()}}
    rng = np.random.RandomState(0); t = {}
    oth = [(D[k][1][s_], {v: D[k][3][v][s_] for v in VS}) for k in D if k != nme for s_ in [rng.permutation(len(D[k][0]))[:300]]]
    w = np.concatenate([np.full(len(c), 1 / len(c)) for c, _ in oth]); Co = np.concatenate([c for c, _ in oth])
    t["fixed"] = C[:, (Co * w[:, None]).sum(0).argmax()].mean()
    for v in VS:
        Vo = np.concatenate([x[v] for _, x in oth]); T = np.unique(np.quantile(Vo, np.linspace(0, 1, 2000)))[::-1]
        k = np.maximum(np.stack([np.searchsorted(-row, -T, side="right") for row in Vo]), 1)
        t[v] = C[idx, counts(V[v], T[(np.take_along_axis(Co, k - 1, 1) * w[:, None]).sum(0).argmax()]) - 1].mean()
    res_tr[nme] = {**{k: 100 * v / orc for k, v in r.items()}, **{k: 100 * v / orc for k, v in t.items()}}
    print(f"done {nme}", flush=True)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
for lab, res in (("FEW LABELS (10 labelled queries of the collection), percent of oracle", res_few), ("TRANSFER (parameter from the other twelve collections), percent of oracle", res_tr)):
    T = pd.DataFrame(res).T; T.loc["macro-average"] = T.mean(); T.loc["wins vs drop"] = (T.iloc[:-1].gt(T.iloc[:-1]["drop"], axis=0)).sum()
    print(f"\n== {lab}; scores: {A.scores} ==\n" + T.round(1).to_string())
    T.to_csv(Path(__file__).resolve().parent / "out" / f"p24_{'few' if lab.startswith('FEW') else 'transfer'}_{A.scores}.csv")
