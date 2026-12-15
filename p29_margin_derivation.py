"""Does the margin rule follow from F1-optimal thresholding of top-anchored scores? (exploratory)

The argument under test has two steps.  (1) If the probability of relevance of a passage is a fixed
function of its score minus a query-specific shift, P = sigmoid(a (s - c_q)), and the shift follows the
top score, c_q = s_1 - m, then P depends only on the drop s_1 - s.  (2) The cut that maximises the
expected F1 keeps the passages whose probability exceeds a level, so under (1) it is a threshold on the
drop, which is the margin rule.

For each collection the script measures, with query-level five-fold cross-validation:

* the held-out log loss of three two-parameter logistic models of relevance, on the raw score, on the
  drop from the top score and on the drop divided by the score range, against the base rate;
* a model with one intercept per query (fitted in sample, an upper bound) and how well those intercepts
  are predicted by the top score: step (1) predicts a slope of -1 for intercept / a against s_1;
* the F1 of the plug-in cut, k = argmax_k 2 sum_{i<=k} p_i / (k + sum_i p_i), with the held-out
  probabilities of the drop model, next to the margin rule and the fixed depth fitted on the same folds.

All collections were already used for selection, so this is an explanation, not a confirmation.

Usage: python p29_margin_derivation.py [--outdir out|out_minilm6|out_bgebase]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

H = Path.home() / "replica_cohen"; N, FOLDS = 200, 5
ap = argparse.ArgumentParser(); ap.add_argument("--outdir", default="out"); A = ap.parse_args()
SETS = [("dl19", H / "extras" / "bert-l2_dl19_B_head-only_Cohen_detD_candidates.csv", 2), ("dl20", H / "extras" / "bert-l2_dl20_B_head-only_Cohen_detD_candidates.csv", 2)] if A.outdir == "out" else []
for root in ("ood2", "ood3"):
    SETS += [(p.name.split("_s1_")[0], p, 1) for p in sorted((H / root / A.outdir).glob("*_s1_candidates.csv"))]


def load(path, rel):
    """Scores in ranked order and 0/1 relevance of the queries with a relevant passage among the candidates."""
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S, Y = [], []
    for _, g in cand.groupby("query_id", sort=False):
        if len(g) != N:
            continue
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
        y = (g["rel"].to_numpy()[o] >= rel).astype(float)
        if y.sum() > 0:
            S.append(det[o]); Y.append(y)
    return np.stack(S), np.stack(Y)


def nll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_logistic(x, y):
    """Two-parameter logistic regression by maximum likelihood; returns slope and intercept."""
    f = lambda w: nll(expit(w[0] * x + w[1]), y)
    g = lambda w: np.array([((expit(w[0] * x + w[1]) - y) * x).mean(), (expit(w[0] * x + w[1]) - y).mean()])
    return minimize(f, np.array([1.0, np.log(y.mean() / (1 - y.mean()))]), jac=g, method="BFGS").x


def per_query_intercepts(S, Y):
    """Common slope and one intercept per query, in sample: for a given slope every intercept solves its own
    one-dimensional likelihood equation (Newton steps, vectorised), and the slope is found by a scalar search."""
    def intercepts(a):
        b = -a * S.mean(1)
        for _ in range(60):
            p = expit(a * S + b[:, None]); b = b - np.clip((p - Y).sum(1) / np.maximum((p * (1 - p)).sum(1), 1e-9), -2, 2)
        return b
    f = lambda a: nll(expit(a * S + intercepts(a)[:, None]), Y)
    a = minimize_scalar(f, bounds=(0.05, 5.0), method="bounded").x; return a, intercepts(a), f(a)


def f1_curves(Y):
    hits = np.cumsum(Y, 1); k = np.arange(1, N + 1); return 2 * hits / (k + Y.sum(1, keepdims=True))


rows = []
for name, path, rel in SETS:
    S, Y = load(path, rel); nq = len(S); C = f1_curves(Y); idx = np.arange(nq)
    top, lo = S[:, :1], S[:, -1:]; X = {"raw": S, "drop": S - top, "range": (S - top) / (top - lo + 1e-8)}
    fold = np.random.RandomState(0).permutation(nq) % FOLDS
    loss = {k: 0.0 for k in ("base", "raw", "drop", "range")}; f1 = {k: np.zeros(nq) for k in ("fixed", "margin", "plugin")}
    for k in range(FOLDS):
        tr, te = fold != k, fold == k; w_te = te.sum() / nq
        loss["base"] += w_te * nll(np.full(Y[te].shape, Y[tr].mean()), Y[te])
        for v in ("raw", "drop", "range"):
            a, b = fit_logistic(X[v][tr].ravel(), Y[tr].ravel()); p = expit(a * X[v][te] + b); loss[v] += w_te * nll(p, Y[te])
            if v == "drop":
                cp = np.cumsum(p, 1); kk = (2 * cp / (np.arange(1, N + 1) + p.sum(1, keepdims=True))).argmax(1); f1["plugin"][te] = C[te][np.arange(te.sum()), kk]
        f1["fixed"][te] = C[te, C[tr].mean(0).argmax()]
        D = -X["drop"]; grid = np.quantile(D[tr], np.linspace(0.0, 0.7, 300))
        cut = lambda M, t: np.maximum((M <= t).sum(1), 1) - 1
        best = max(grid, key=lambda t: C[tr][np.arange(tr.sum()), cut(D[tr], t)].mean()); f1["margin"][te] = C[te][np.arange(te.sum()), cut(D[te], best)]
    a, bq, l_q = per_query_intercepts(S, Y); cq = -bq / a; slope, inter = np.polyfit(S[:, 0], cq, 1); r2 = np.corrcoef(S[:, 0], cq)[0, 1] ** 2
    orc = C.max(1).mean()
    rows.append({"collection": name, "queries": nq, "ll_base": loss["base"], "ll_raw": loss["raw"], "ll_drop": loss["drop"], "ll_range": loss["range"], "ll_perquery_insample": l_q,
                 "shift_slope_on_s1": slope, "shift_r2_with_s1": r2, "sd_s1": S[:, 0].std(), "pct_fixed": 100 * f1["fixed"].mean() / orc, "pct_margin": 100 * f1["margin"].mean() / orc, "pct_plugin": 100 * f1["plugin"].mean() / orc})
    r = rows[-1]; print(f"{name:26s} q={nq:5d} | log loss base {r['ll_base']:.4f} raw {r['ll_raw']:.4f} drop {r['ll_drop']:.4f} range {r['ll_range']:.4f} per-query(in) {r['ll_perquery_insample']:.4f}"
                        f" | shift vs s1: slope {slope:+.2f} R2 {r2:.2f} | % oracle fixed {r['pct_fixed']:.1f} margin {r['pct_margin']:.1f} plug-in {r['pct_plugin']:.1f}", flush=True)
T = pd.DataFrame(rows); T.to_csv(Path(__file__).resolve().parent / "out" / f"p29_margin_derivation_{A.outdir}.csv", index=False)
gain = lambda v: (T["ll_raw"] - T[v]) / (T["ll_raw"] - T["ll_perquery_insample"])
print(f"\n{len(T)} collections. Drop model has lower held-out log loss than the raw model in {(T.ll_drop < T.ll_raw).sum()}, range lower than drop in {(T.ll_range < T.ll_drop).sum()}.")
print(f"Share of the gap between the raw model and the per-query-intercept model closed (median): drop {gain('ll_drop').median():.2f}, range {gain('ll_range').median():.2f}")
print(f"Slope of the per-query shift on s_1 (prediction: +1 for c_q, i.e. shift follows the top score): median {T.shift_slope_on_s1.median():+.2f}, median R2 {T.shift_r2_with_s1.median():.2f}")
print(f"Percent of oracle, mean over collections: fixed {T.pct_fixed.mean():.1f}, margin {T.pct_margin.mean():.1f}, plug-in expected-F1 cut on the drop model {T.pct_plugin.mean():.1f}")
