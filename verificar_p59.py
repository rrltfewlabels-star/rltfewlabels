"""Independent checks of p59 (Choppy with the recipe chosen by cross-validation inside the labelled queries).

Reads out/p59_choppy_cv_<rr>.jsonl and the report out/p59_choppy_cv_<rr>.txt and checks, without calling the
code of p59 except in the last block:

  1. structure: 100 runs, five collections, four sizes, training sets 0 to 4 in every cell;
  2. selection: the chosen learning rate and epoch are the ones with the highest stored validation F1 (ties to
     the smaller epoch, then to the larger learning rate, as the plan states), the cross-validated value is the
     stored test checkpoint of that recipe, and the fixed recipe is the checkpoint 0.001/300;
  3. rules: oracle, fixed depth and margin rule recomputed from the candidate files with the helpers of
     verificar_p47_p54.py, for every collection with ten labelled queries;
  4. report: the macro-averages and the differences to the margin rule recomputed from the runs and compared
     with the numbers printed in the report;
  5. with --retrain, two cells are trained again on the CPU with the functions of p59 and compared with the
     stored values.  This repeats the computation on another device, so it measures reproducibility; it is not
     an independent implementation.

One line per check: [PASS] or [FAIL] with the recomputed value, the stated value and the tolerance.

Usage: RR=minilm6 python verificar_p59.py [--retrain] > out/VERIFICACION_p59_minilm6.txt
"""
import collections
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

import verificar_p47_p54 as v

RR = os.environ.get("RR", "minilm6"); HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; H = Path.home() / "replica_cohen"
LOG = OUT / f"p59_choppy_cv_{RR}.jsonl"; TXT = OUT / f"p59_choppy_cv_{RR}.txt"; SIZES = (10, 30, 100, 300)
COLLECTIONS = [("ood2", "hotpotqa"), ("ood2", "nq"), ("ood3", "fever"), ("ood3", "quora"), ("ood3", "cqadupstack-tex")]
LINES = []


def say(ok, name, got, stated, tol):
    LINES.append("PASS" if ok else "FAIL"); print(f"[{LINES[-1]}] {name}: recomputed {got} | stated {stated} | tolerance {tol}")


def structure(R):
    cells = collections.defaultdict(set)
    for r in R:
        cells[(r["collection"], r["n"])].add(r["seed"])
    say(len(R) == 100, "number of runs", len(R), 100, "exact")
    say(set(cells) == {(c, n) for _, c in COLLECTIONS for n in SIZES}, "cells (collection, n)", len(cells), 20, "exact")
    say(all(s == set(range(5)) for s in cells.values()), "training sets 0 to 4 in every cell", sum(s == set(range(5)) for s in cells.values()), 20, "exact")


def selection(R):
    same = value = fixed = 0
    for r in R:
        val = {(float(k.split("/")[0]), int(k.split("/")[1])): x for k, x in r["validation"].items()}
        lr, ep = max(val, key=lambda x: (round(val[x], 9), -x[1], x[0])); same += (lr, ep) == (r["chosen lr"], r["chosen epoch"])
        value += r["test checkpoints"][f"{r['chosen lr']}/{r['chosen epoch']}"] == r["choppy-shape, cross-validated"]; fixed += r["test checkpoints"]["0.001/300"] == r["choppy-shape, fixed recipe"]
    say(same == len(R), "chosen recipe is the best stored validation F1", same, len(R), "exact")
    say(value == len(R), "cross-validated value is the test checkpoint of the chosen recipe", value, len(R), "exact")
    say(fixed == len(R), "fixed recipe is the test checkpoint 0.001/300", fixed, len(R), "exact")


def rules(R):
    S = {(r["collection"], r["n"], r["seed"]): r for r in R}
    for root, name in COLLECTIONS:
        rows = collections.OrderedDict()
        for r in csv.DictReader(open(H / root / ("out_minilm6" if RR == "minilm6" else "out_bgem3") / f"{name}_s1_candidates.csv")):
            rows.setdefault(r["query_id"], []).append((-float(r["ce_deterministic"]), float(r["cand_rank_bm25"]), int(float(r["rel"]) >= 1)))
        D, Y = [], []
        for q, L in rows.items():
            if len(L) == 200 and sum(x[2] for x in L) > 0:
                L.sort(key=lambda x: (x[0], x[1])); s = np.array([-x[0] for x in L]); D.append(s[0] - s); Y.append([x[2] for x in L])
        D, Y = np.stack(D), np.array(Y, float); F = v.fbeta(Y, 1); perm = np.random.RandomState(0).permutation(len(D)); te, pool = perm[:1000], perm[1000:]; worst = {"oracle": 0.0, "fixed": 0.0, "margin": 0.0}
        for seed in range(5):
            tr = pool[np.random.RandomState(seed).permutation(len(pool))[:10]]; c = v.counts(D[te], v.best_margin(D[tr], F[tr]))
            got = {"oracle": F[te].max(1).mean(), "fixed": F[te, int(np.argmax(F[tr].mean(0)))].mean(), "margin": F[te, c - 1].mean()}
            for k in worst:
                worst[k] = max(worst[k], abs(got[k] - S[(name, 10, seed)][k]))
        for k, d in worst.items():
            say(d <= 0.0005, f"{name}, n=10, five training sets: largest difference of the {k} F1 to the stored one", f"{d:.6f}", "0", 0.0005)


def report(R):
    cols = ["fixed", "margin", "range", "choppy-shape, fixed recipe", "choppy-shape, cross-validated"]; pct = {}
    for _, name in COLLECTIONS:
        for n in SIZES:
            g = [r for r in R if r["collection"] == name and r["n"] == n]; o = np.mean([r["oracle"] for r in g]); pct[(name, n)] = {c: 100 * np.mean([r[c] for r in g]) / o for c in cols}
    macro = {n: {c: np.mean([pct[(name, n)][c] for _, name in COLLECTIONS]) for c in cols} for n in SIZES}; text = TXT.read_text(); block = text.split("macro-average over")[1].split("chosen recipes")[0]
    for n in SIZES:
        stated = [float(x) for x in re.search(rf"^{n}\s+(.*)$", block, re.M).group(1).split()]
        for c, s in zip(cols, stated):
            say(abs(macro[n][c] - s) <= 0.05, f"macro-average, n={n}, {c}", f"{macro[n][c]:.2f}", s, 0.05)
    line = re.search(r"macro-average: (\S+); (.*)", text); diffs = dict(re.findall(r"n=(\d+) ([+-]\d+\.\d)", line.group(2)))
    for n in SIZES:
        d = macro[n]["choppy-shape, cross-validated"] - macro[n]["margin"]; say(abs(d - float(diffs[str(n)])) <= 0.05, f"macro-average, n={n}: Choppy cross-validated minus margin rule", f"{d:+.2f}", diffs[str(n)], 0.05)
    reach = [n for n in SIZES if macro[n]["choppy-shape, cross-validated"] >= macro[10]["margin"]]; say(str(min(reach) if reach else "never") == line.group(1), "smallest n at which Choppy reaches the margin rule fitted with ten queries", min(reach) if reach else "never", line.group(1), "exact")
    for _, name in COLLECTIONS:
        st = dict(re.findall(r"n=(\d+) ([+-]\d+\.\d)", re.search(rf"^  {re.escape(name)}: .*$", text, re.M).group(0))); worst = max(abs(pct[(name, n)]["choppy-shape, cross-validated"] - pct[(name, n)]["margin"] - float(st[str(n)])) for n in SIZES)
        say(worst <= 0.05, f"{name}: differences to the margin rule at the four sizes, largest deviation from the report", f"{worst:.3f}", "0", 0.05)


def retrain(R):
    S = {(r["collection"], r["n"], r["seed"]): r for r in R}; sys.argv = [sys.argv[0], "report"]
    import p59_choppy_cv as p
    want = {"hotpotqa": (10, 0), "nq": (10, 1)}
    for CH, name, _, C, te, pool, V, X in p.cells():
        if name in want:
            n, seed = want[name]; r = p.one(CH, name, C, te, pool, V, X, n, seed); s = S[(name, n, seed)]
            say((r["chosen lr"], r["chosen epoch"]) == (s["chosen lr"], s["chosen epoch"]), f"retrained on CPU, {name}, n={n}, seed {seed}: chosen recipe", f"{r['chosen lr']}/{r['chosen epoch']}", f"{s['chosen lr']}/{s['chosen epoch']}", "exact")
            for k in ("choppy-shape, fixed recipe", "choppy-shape, cross-validated"):
                say(abs(r[k] - s[k]) <= 0.002, f"retrained on CPU, {name}, n={n}, seed {seed}: {k}", f"{r[k]:.4f}", f"{s[k]:.4f}", 0.002)
        if name == "nq":
            break


if __name__ == "__main__":
    R = [json.loads(line) for line in open(LOG)]
    structure(R); selection(R); rules(R); report(R)
    if "--retrain" in sys.argv:
        retrain(R)
    print(f"\n{LINES.count('PASS')} PASS, {LINES.count('FAIL')} FAIL")
