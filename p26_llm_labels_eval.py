"""Can labels produced by a language model replace human labels for fitting the drop threshold? (exploratory)

For each collection the threshold delta is fitted on the same 10 queries (draw 0 of the few-label
protocol) in three ways: with the human judgments of all 200 candidates, with the human judgments of
the 30 top passages only, and with the labels that an LLM assessor gave to those 30 passages without
seeing the human judgments.  Each delta is then evaluated on all the other queries against the human
judgments.  Label-free rules and a fixed depth fitted on the same 10 queries are the references.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H0 = Path.home() / "replica_cohen"


class P:
    """The collections and files of the labelling experiment (same as in p25_llm_labels_prepare)."""
    SETS = ["dl19", "dl20", "trec-covid", "fiqa", "nq", "dbpedia-entity"]

    @staticmethod
    def files(name):
        if name in ("dl19", "dl20"):
            return None, None, H0 / "extras" / f"bert-l2_{name}_B_head-only_Cohen_detD_candidates.csv", 2
        root = H0 / ("ood" if name in ("trec-covid", "fiqa", "dbpedia-entity") else "ood2")
        return None, None, root / "out" / f"{name}_s1_candidates.csv", 1


H = Path.home() / "replica_cohen"; N, TOP = 200, 30


def curve(y, R):
    hits = np.cumsum(y); return np.where(hits > 0, 2 * hits / (np.arange(1, N + 1) + max(R, 1)), 0.0)


def fit(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


rows = []
for name in P.SETS:
    lab_file = H / "llm_labels" / f"{name}_labels.json"
    if not lab_file.exists():
        print(name, "labels missing"); continue
    _, _, cf, rel = P.files(name); cand = pd.read_csv(cf, dtype={"query_id": str, "doc_name": str}); S, Y, ids = [], [], []
    for q, g in cand.groupby("query_id", sort=False):
        y = (g["rel"].to_numpy() >= rel).astype(float)
        if y.sum() == 0:
            continue
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); S.append(det[o]); Y.append(y[o]); ids.append(q)
    S, Y = np.stack(S), np.stack(Y); nq = len(S); C = np.stack([curve(y, y.sum()) for y in Y]); V = -(S[:, :1] - S)
    perm = np.random.RandomState(0).permutation(nq); tr, te = perm[:10], perm[10:]; ti = np.arange(len(te))
    key = json.load(open(H / "llm_labels_key" / f"{name}_key.json")); lab = {x["item"]: int(x["rel"]) for x in json.load(open(lab_file))}
    assert len(lab) == len(key) == 10 * TOP and [k["query_id"] for k in key[::TOP]] == [ids[j] for j in tr]
    hum = np.array([k["human_rel"] for k in key]).reshape(10, TOP); llm = np.array([lab[k["item"]] for k in key]).reshape(10, TOP)
    assert np.array_equal(hum, Y[tr][:, :TOP])
    pad = lambda M: np.concatenate([M, np.zeros((10, N - TOP))], 1)
    C30 = np.stack([curve(y, y.sum()) for y in pad(hum)]); CL = np.stack([curve(y, y.sum()) for y in pad(llm)])
    orc = C[te].max(1).mean(); ev = lambda t: 100 * C[te, np.maximum((V[te] >= t).sum(1), 1) - 1].mean() / orc
    g = (S[te][:, :-1] - S[te][:, 1:])[:, :180].argmax(1); a, b = hum.ravel(), llm.ravel(); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    d = {"human200": fit(V[tr], C[tr]), "human30": fit(V[tr], C30), "llm30": fit(V[tr], CL)}
    rows.append({"collection": name, "test queries": len(te), "maxgap": 100 * C[te][ti, g].mean() / orc, "adaptive-k": 100 * C[te][ti, np.minimum(g + 5, N - 1)].mean() / orc,
                 "fixed(human200)": 100 * C[te, C[tr].mean(0).argmax()].mean() / orc, **{f"drop({k})": ev(t) for k, t in d.items()}, **{f"delta({k})": -t for k, t in d.items()},
                 "agreement": po, "kappa": (po - pe) / (1 - pe), "human positives": int(a.sum()), "llm positives": int(b.sum()), "queries with no llm positive": int((llm.sum(1) == 0).sum())})
T = pd.DataFrame(rows).set_index("collection"); T.loc["macro-average"] = T.mean()
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print("percent of oracle on the held-out queries (evaluated with human judgments); one draw of 10 labelled queries")
print(T[["test queries", "maxgap", "adaptive-k", "fixed(human200)", "drop(human200)", "drop(human30)", "drop(llm30)"]].round(1).to_string())
print("\nfitted thresholds and agreement between the LLM and the human labels on the 300 judged passages")
print(T[["delta(human200)", "delta(human30)", "delta(llm30)", "agreement", "kappa", "human positives", "llm positives", "queries with no llm positive"]].round(2).to_string())
