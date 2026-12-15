"""Anchor passages: can the per-query score shift be measured directly? (exploratory)

The margin rule uses the top score as the reference of each query.  Here the reference is the score the
re-ranker gives to a passage that is the same for every query, an "anchor": the empty passage, the
query itself used as passage, or a fixed sentence without content.  If an anchor captures the shift,
scores minus the anchor are comparable across queries and, possibly, across collections.

Stages:
  score   one forward pass per query and anchor, for the public re-rankers (GPU)
  report  (a) how much of the variation of the best raw threshold each reference explains;
          (b) the anchored rules with 10 labelled queries, next to the rules of p30;
          (c) transfer without labels: threshold fitted on the other collection units and applied to
              the held-out one, for every rule.

All collections were already used, so nothing here is a confirmation.

Usage: python p43_anchor_passages.py score|report
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "replica_cohen"; W = H / "p43"; N, DRAWS, NL = 200, 200, 10
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
MODELS = [("out_minilm6", "MiniLM-L6", "cross-encoder/ms-marco-MiniLM-L-6-v2"), ("out_bgebase", "bge-reranker-base", "BAAI/bge-reranker-base")]
ANCHORS = {"empty": None, "self": None, "generic": "This passage does not contain any information that is relevant to the question."}


def score():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    W.mkdir(exist_ok=True)
    for tag, _, name in MODELS:
        if (W / f"anchors_{tag}.json").exists():
            continue
        tok = AutoTokenizer.from_pretrained(name); model = AutoModelForSequenceClassification.from_pretrained(name).cuda().eval(); out = {}
        for _, root, _ in SETS:
            for d in sorted((H / root / "pools").iterdir()):
                if not (d / "queries.json").exists():
                    continue
                Q = json.load(open(d / "queries.json")); ids = list(Q); res = {q: [] for q in ids}
                for a, text in ANCHORS.items():
                    passages = [("" if a == "empty" else Q[q] if a == "self" else text) for q in ids]
                    for i in range(0, len(ids), 24):
                        b = tok([Q[q] for q in ids[i:i + 24]], passages[i:i + 24], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                            v = model(**b).logits.float().squeeze(-1).cpu().tolist()
                        for q, x in zip(ids[i:i + 24], v):
                            res[q].append(x)
                out[d.name] = res; print(tag, d.name, len(ids), flush=True)
        json.dump(out, open(W / f"anchors_{tag}.json", "w"))


def load(path, anchors):
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, C, A = [], [], []
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum())); A.append(anchors[q])
    return np.stack(S), np.stack(C), np.array(A)


def views(S, A):
    V = {"raw": S, "drop": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}
    V.update({f"anchor-{a}": S - A[:, j:j + 1] for j, a in enumerate(ANCHORS)}); return V


def cut(V, C, t):
    return C[np.arange(len(V)), np.maximum((V >= t).sum(1), 1) - 1]


def fit_exact(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1); return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def fit_grid(V, C, w):
    """Threshold on a grid of 1 500 quantiles that maximises the weighted mean F1 (w gives every collection the same weight)."""
    grid = np.quantile(V, np.linspace(0.5, 1.0, 1500)); best, tb = -1.0, grid[0]
    for t in grid:
        m = float((cut(V, C, t) * w).sum())
        if m > best:
            best, tb = m, t
    return tb


def report():
    OUT = Path(__file__).resolve().parent / "out"
    for tag, label, _ in MODELS:
        ANC = json.load(open(W / f"anchors_{tag}.json")); D = {}
        for conf, root, prefix in SETS:
            for path in sorted((H / root / tag).glob("*_s1_candidates.csv")):
                name = path.name.split("_s1_")[0]; S, C, A = load(path, ANC[name]); D[name] = (conf, prefix.rstrip("-") if prefix and name.startswith(prefix) else name, S, C, A, views(S, A))
        rules = ["raw", "drop", "range"] + [f"anchor-{a}" for a in ANCHORS]; print(f"\n=== {label} ===")
        # (a) what explains the raw score at the best cut of each query
        rows = []
        for name, (conf, unit, S, C, A, V) in D.items():
            thr = S[np.arange(len(S)), C.argmax(1)]; rows.append({"unit": unit, "top score": np.corrcoef(S[:, 0], thr)[0, 1] ** 2, **{f"anchor-{a}": np.corrcoef(A[:, j], thr)[0, 1] ** 2 for j, a in enumerate(ANCHORS)}})
        print("(a) R2 between the reference and the raw score at the best cut, mean over units: " + ", ".join(f"{c} {v:.2f}" for c, v in pd.DataFrame(rows).groupby("unit").mean().mean().items()))
        # (b) ten labelled queries
        res = []
        for name, (conf, unit, S, C, A, V) in D.items():
            nq = len(S); acc = {r: np.zeros(nq) for r in rules + ["fixed"]}; cnt = np.zeros(nq)
            for d in range(DRAWS):
                perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1; acc["fixed"][te] += C[te, C[tr].mean(0).argmax()]
                for r in rules:
                    acc[r][te] += cut(V[r][te], C[te], fit_exact(V[r][tr], C[tr]))
            res.append({"unit": unit, "oracle": C.max(1).mean(), **{r: (acc[r] / np.maximum(cnt, 1)).mean() for r in acc}})
        u = pd.DataFrame(res).groupby("unit").mean(); pct = (100 * u.drop(columns="oracle").div(u["oracle"], axis=0)).mean()
        print("(b) 10 labelled queries, percent of oracle, macro-average over 15 units: " + ", ".join(f"{c} {v:.1f}" for c, v in pct.items()))
        # (c) no labels in the target collection: threshold fitted on the other units
        rs = np.random.RandomState(0); sub = {n: rs.permutation(len(v[2]))[:300] for n, v in D.items()}; res = []
        for name, (conf, unit, S, C, A, V) in D.items():
            others = [n for n, v in D.items() if v[1] != unit]; w = np.concatenate([np.full(len(sub[n]), 1 / len(sub[n])) for n in others]); w /= w.sum(); Ctr = np.concatenate([D[n][3][sub[n]] for n in others])
            row = {"unit": unit, "oracle": C.max(1).mean(), "fixed": C[:, int((Ctr * w[:, None]).sum(0).argmax())].mean(), "maxgap": C[np.arange(len(S)), (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)].mean()}
            for r in rules:
                row[r] = cut(V[r], C, fit_grid(np.concatenate([D[n][5][r][sub[n]] for n in others]), Ctr, w)).mean()
            res.append(row)
        u = pd.DataFrame(res).groupby("unit").mean(); p = 100 * u.drop(columns="oracle").div(u["oracle"], axis=0)
        print("(c) no labels in the target collection (threshold from the other 14 units), percent of oracle:"); print(p.round(1).to_string()); print("macro-average: " + ", ".join(f"{c} {v:.1f}" for c, v in p.mean().items()))
        print("units where each rule is best: " + ", ".join(f"{c} {int((p.idxmax(1) == c).sum())}" for c in p.columns))


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
