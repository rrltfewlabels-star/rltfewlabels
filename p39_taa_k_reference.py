"""Tail-Aware Adaptive-k following the authors' released code (descriptive baseline).

The first implementation (p31) followed the text of the paper (arXiv 2606.11907) and filled three gaps
by choice.  The released code (anonymous.4open.science/r/pkdd2026taak, files TAA-k.py and reranker.py)
differs from that reading; this script follows the code:

* knee: x_i = i / (n - 1), y_i = (s_i - s_n) / (s_1 - s_n), index maximising y_i - (1 - x_i), plus one;
* window radius int(sqrt(n * log10(n))) around the knee, candidates k from max(1, knee - radius) to
  min(knee + radius, n - 5);
* for a candidate k the exceedances are s_k - s_i for the passages from position k + 1 on, together
  with one zero (the code includes the passage at index k of the 0-based list); a generalised Pareto
  distribution is fitted with scipy.stats.genpareto.fit(exceedances, loc=0), where loc=0 is a starting
  value and not a constraint, and the statistic is scipy.stats.cramervonmises against the fitted law;
* the candidate with the strictly smallest statistic is the number of passages kept.

Stages: export (scores of every collection to one compact file per re-ranker), run (the cuts; many
processes, can run on another machine), report (percent of the oracle next to the rules of p30).

Usage: python p39_taa_k_reference.py export|run|report [processes]
"""
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

H = Path.home() / "replica_cohen"; W = H / "p39"; N = 200
SETS = [("p22", "ood2", ""), ("p27", "ood3", "cqadupstack-"), ("p28", "ood4", "bright-")]
TAGS = ("out", "out_minilm6", "out_bgebase")


def taa_k(desc):
    """Number of passages kept, following TAA-k.py and reranker.py of the released code."""
    from scipy.stats import cramervonmises, genpareto
    s = np.asarray(desc, float); n = len(s)
    if s[0] == s[1]:
        knee = 1
    else:
        x = np.arange(n) / (n - 1); y = (s - s[-1]) / (s[0] - s[-1]); knee = int(np.argmax(y - (1 - x))) + 1
    radius = int(np.sqrt(n * np.log10(max(n, 2)))); lo = max(1, knee - radius); last = min(max(lo, knee + radius), n - 5); best, kbest = np.inf, min(n, lo)
    if last < lo:
        return kbest
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(lo, last + 1):
            e = s[k] - s[k:]
            try:
                stat = cramervonmises(e, "genpareto", args=genpareto.fit(e, loc=0)).statistic
            except Exception:
                continue
            if stat < best:
                best, kbest = stat, k
    return kbest


def export():
    import pandas as pd
    W.mkdir(exist_ok=True)
    for tag in TAGS:
        arrays = {}
        for conf, root, prefix in SETS:
            for path in sorted((H / root / tag).glob("*_s1_candidates.csv")):
                cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); S = []
                for _, g in cand.groupby("query_id", sort=False):
                    det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det))
                    if (g["rel"].to_numpy() >= 1).any():
                        S.append(det[o])
                arrays[path.name.split("_s1_")[0]] = np.stack(S)
        np.savez_compressed(W / f"scores_{tag}.npz", **arrays); print(tag, len(arrays), "collections", sum(len(v) for v in arrays.values()), "queries", flush=True)


def run(processes):
    with Pool(processes) as pool:
        for tag in TAGS:
            Z = np.load(W / f"scores_{tag}.npz"); out = {}
            for name in Z.files:
                out[name] = np.array(pool.map(taa_k, list(Z[name]), chunksize=8)); print(tag, name, len(out[name]), "median cut", int(np.median(out[name])), flush=True)
            np.savez_compressed(W / f"cuts_{tag}.npz", **out)


def report():
    import pandas as pd
    OUT = Path(__file__).resolve().parent / "out"
    for tag, label in zip(TAGS, ("BERT-L2", "MiniLM-L6", "bge-reranker-base")):
        R = pd.read_csv(OUT / f"p30_perquery_{tag}.csv"); P = pd.read_csv(OUT / f"p31_perquery_{tag}.csv"); K = np.load(W / f"cuts_{tag}.npz"); rows = []
        for conf, root, prefix in SETS:
            for path in sorted((H / root / tag).glob("*_s1_candidates.csv")):
                name = path.name.split("_s1_")[0]; cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); f = []
                for _, g in cand.groupby("query_id", sort=False):
                    det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
                    if y.sum() > 0:
                        f.append(2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum()))
                f = np.stack(f); k = K[name]; assert len(k) == len(f); rows.append(pd.DataFrame({"collection": name, "taa-k (code)": f[np.arange(len(f)), k - 1], "cut": k}))
        T = pd.concat(rows, ignore_index=True); assert (T["collection"].values == R["collection"].values).all(); R["taa-k (code)"] = T["taa-k (code)"]; R["taa-k (paper text)"] = P["taa-k"]; R["surprise"] = P["surprise"]
        cols = ["adaptive-k", "maxgap", "taa-k (paper text)", "taa-k (code)", "surprise", "fixed", "drop", "range"]
        pu = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle"] + cols].mean().groupby(level=["conf", "unit"], sort=False).mean(); pct = 100 * pu[cols].div(pu["oracle"], axis=0)
        print(f"\n=== {label}: percent of oracle F1; median TAA-k (code) cut {int(T['cut'].median())} ===\n{'':28s}" + " ".join(f"{c:>18s}" for c in cols))
        for (conf, unit), v in pct.iterrows():
            print(f"{conf:6s}{unit:22s}" + " ".join(f"{x:18.1f}" for x in v))
        print(f"{'all':6s}{'macro-average':22s}" + " ".join(f"{x:18.1f}" for x in pct.mean(0)))
        for a, b in (("range", "taa-k (code)"), ("taa-k (code)", "fixed"), ("taa-k (code)", "maxgap")):
            d = pu[a] - pu[b]; print(f"  {a} - {b}: macro-average {d.mean():+.4f} F1, positive in {(d > 0).sum()}/{len(d)} units")


if __name__ == "__main__":
    {"export": export, "report": report}.get(sys.argv[1], lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 8))()
