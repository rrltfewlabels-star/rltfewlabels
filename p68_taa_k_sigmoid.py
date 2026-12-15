"""Tail-Aware Adaptive-k on sigmoid-transformed re-ranker scores (sensitivity to the scale of the scores, descriptive).

The method was designed for similarity scores; the re-rankers here give logits.  The released code already
rescales the list to [0, 1] to find the knee, and the fitted tail law has a free scale, so a linear rescaling
cannot change the cut; a non-linear one can.  This script applies the logistic function to every score and runs
the function of p39_taa_k_reference.py without modification.  The result with the reference code on the raw
scores is kept and shown next to it.

Stages:
  gate    the function applied to the raw scores of two collections must return the cuts stored by p39
  run     the cuts on the transformed scores, to ~/replica_cohen/p39/cuts_sigmoid_<tag>.npz
  report  percent of the oracle F1 (macro-average over units) for both versions, next to fixed depth and range

Usage: python p68_taa_k_sigmoid.py gate|run|report [processes]
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import p39_taa_k_reference as p


def gate(processes):
    with Pool(processes) as pool:
        for tag in p.TAGS:
            Z, K = np.load(p.W / f"scores_{tag}.npz"), np.load(p.W / f"cuts_{tag}.npz")
            for name in ("arguana", "scidocs"):
                got = np.array(pool.map(p.taa_k, list(Z[name]), chunksize=8)); print(f"gate {tag} {name}: cuts equal to those stored by p39 in {int((got == K[name]).sum())} of {len(got)} queries", flush=True)


def run(processes):
    with Pool(processes) as pool:
        for tag in p.TAGS:
            Z = np.load(p.W / f"scores_{tag}.npz"); out = {}
            for name in Z.files:
                out[name] = np.array(pool.map(p.taa_k, list(1 / (1 + np.exp(-Z[name]))), chunksize=8)); print(tag, name, len(out[name]), "median cut", int(np.median(out[name])), flush=True)
            np.savez_compressed(p.W / f"cuts_sigmoid_{tag}.npz", **out)
    print("SIGMOID_DONE")


def report():
    import pandas as pd
    OUT = Path(__file__).resolve().parent / "out"
    print("percent of the oracle F1, macro-average over the 15 units; median number of passages kept\nre-ranker           fixed  range | taa-k (code), raw scores: percent, median cut | taa-k (code), sigmoid of the scores: percent, median cut | units where the sigmoid version is higher")
    for tag, label in zip(p.TAGS, ("BERT-L2", "MiniLM-L6", "bge-reranker-base")):
        R = pd.read_csv(OUT / f"p30_perquery_{tag}.csv"); K = {v: np.load(p.W / f"cuts{v}_{tag}.npz") for v in ("", "_sigmoid")}; rows = {v: [] for v in K}; cuts = {v: [] for v in K}
        for conf, root, prefix in p.SETS:
            for path in sorted((p.H / root / tag).glob("*_s1_candidates.csv")):
                name = path.name.split("_s1_")[0]; cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); f = []
                for _, g in cand.groupby("query_id", sort=False):
                    det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
                    if y.sum() > 0:
                        f.append(2 * np.cumsum(y) / (np.arange(1, p.N + 1) + y.sum()))
                f = np.stack(f)
                for v in K:
                    k = K[v][name]; assert len(k) == len(f); rows[v].append(f[np.arange(len(f)), k - 1]); cuts[v].append(k)
        R["raw"], R["sigmoid"] = np.concatenate(rows[""]), np.concatenate(rows["_sigmoid"]); cols = ["fixed", "range", "raw", "sigmoid"]
        pu = R.groupby(["conf", "unit", "collection"], sort=False)[["oracle"] + cols].mean().groupby(level=["conf", "unit"], sort=False).mean(); pct = (100 * pu[cols].div(pu["oracle"], axis=0)).mean(0)
        print(f"{label:18s} {pct['fixed']:6.1f} {pct['range']:6.1f} | {pct['raw']:6.1f} {int(np.median(np.concatenate(cuts[''])))} | {pct['sigmoid']:6.1f} {int(np.median(np.concatenate(cuts['_sigmoid'])))} | {(pu['sigmoid'] > pu['raw']).sum()} of {len(pu)}")


if __name__ == "__main__":
    {"gate": gate, "run": run}[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 8) if sys.argv[1] != "report" else report()
