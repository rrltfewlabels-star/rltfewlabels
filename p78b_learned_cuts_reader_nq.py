"""Answers of the reader with the cuts of the learned models on Natural Questions (implements p78b_NOTA_2026-12-15.md; exploratory).

Same training and gate as p78_learned_cuts_reader.py.  The cuts are also computed for the 1 000 questions of the
reader study, which on Natural Questions are not the test queries of the learned models, and the questions that
are in the training set of a run are left out of that run.

Usage: RR=minilm6|bgem3 python p78b_learned_cuts_reader_nq.py cuts --device cuda
       RR=minilm6|bgem3 python p78b_learned_cuts_reader_nq.py report
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STAGE = sys.argv[1]; LIMIT = int(os.environ.get("LIMIT", "0"))
import p78_learned_cuts_reader as p  # noqa: E402

b, a, c, H, HERE, RR, N, CAP, BOOT = p.b, p.a, p.c, p.H, p.HERE, p.RR, p.N, p.CAP, p.BOOT
NAME, SIZES = "nq", (10, 30, 100, 300); PATH = H / "ood2" / p.OUTDIR / f"{NAME}_s1_candidates.csv"; CUTS = HERE / "out" / f"p78b_cuts_nq_{RR}.jsonl"


def sets():
    """Scores, F1 curves, test queries and training pool of the learned models, and the positions of the questions of the reader study."""
    S, C = b.load(PATH); ids = p.load_ids(PATH); assert len(ids) == len(S); pos = {q: i for i, q in enumerate(ids)}
    perm = np.random.RandomState(0).permutation(len(S)); te, pool = perm[:b.NTEST], perm[b.NTEST:]
    plan = json.load(open(H / "ragv" / f"{NAME}__{RR}" / "plan.json"))["queries"]; missing = [q["qid"] for q in plan if q["qid"] not in pos]
    assert not missing, f"{len(missing)} questions of the reader study are not in the candidate file"
    return S, C, te, pool, np.array([pos[q["qid"]] for q in plan]), plan


def cuts():
    spec = importlib.util.spec_from_file_location("choppy_orig", HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "experiments" / "choppy_cutoff_n18.py"); CH = importlib.util.module_from_spec(spec); spec.loader.exec_module(CH)
    S, C, te, pool, rd, plan = sets(); X = b.shape(S)["choppy-shape"]; ST = p.stored(); ev = np.concatenate([te, rd])
    done = {(r["model"], r["n"], r["seed"]) for r in map(json.loads, open(CUTS))} if CUTS.exists() else set(); count = 0
    print(f"{NAME} {RR}: {len(rd)} questions of the reader study, {int(np.isin(rd, te).sum())} of them among the test queries of the learned models, {int(np.isin(rd, pool).sum())} in the training pool", flush=True)
    for n in SIZES:
        for seed in b.SEEDS:
            tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]; out = [int(i) for i in np.flatnonzero(np.isin(rd, tr))]
            for model in ("choppy", "attncut"):
                if (model, n, seed) in done:
                    continue
                lr, ep, f1 = ST[(model, NAME, n, seed)]; t0 = time.time()
                k = p.choppy_cuts(CH, X[tr], C[tr], X[ev], seed, lr, ep) if model == "choppy" else p.attncut_cuts(X[tr], C[tr], X[ev], seed, lr, ep)
                got = float(C[te][np.arange(len(te)), k[:len(te)]].mean()); ok = abs(got - f1) < 1e-9
                with open(CUTS, "a") as f:
                    f.write(json.dumps({"model": model, "n": n, "seed": seed, "lr": lr, "epoch": ep, "stored": f1, "reproduced": got, "gate": bool(ok), "left out": out, "cuts": [int(x) + 1 for x in k[len(te):]]}) + "\n")
                print(f"  {model:8s} n={n:3d} seed={seed} recipe {lr:g}/{ep}: reproduced {got:.9f} | stored {f1:.9f} | gate {'PASS' if ok else 'FAIL'} | left out {len(out)} | {time.time() - t0:.0f} s", flush=True)
                count += 1
                if LIMIT and count >= LIMIT:
                    return
    print("P78B_CUTS_DONE", RR, flush=True)


def report():
    import p34_rag_answers as base
    R = [json.loads(line) for line in open(CUTS)]; S, C, te, pool, rd, plan = sets(); V = b.views(S)["margin"]; nq = len(plan); rows = np.arange(nq); Cr = C[rd]
    idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
    print(f"{NAME}, re-ranker {RR}: {len(R)} runs, {sum(r['gate'] for r in R)} pass the gate; questions of the reader study left out per run (in the training set): " + ", ".join(f"n={n}: {np.mean([len(r['left out']) for r in R if r['n'] == n]):.1f}" for n in SIZES))
    for tag in ("qwen7b", "phi35", "qwen14b"):
        f = H / "ragv" / f"{NAME}__{RR}" / f"answers_{tag}.jsonl"
        if not f.exists():
            continue
        A = {(r["qid"], r["k"]): r for r in map(json.loads, open(f))}
        AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in plan]); TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in plan], float)
        cf, ct = AF[:, 1:].mean(0), TK[:, 1:].mean(0)
        print(f"\n{NAME}, re-ranker {RR}, reader {tag}; fixed depth 10: {cf[9]:.4f} at {ct[9]:.0f} tokens")
        print(f"{'n':>4s} {'model':8s} runs {'passF1%':>7s} {'pass.':>6s} {'tokens':>6s} {'cap%':>5s} {'ansF1':>7s} | margin: {'pass.':>5s} {'ansF1':>7s} | model - margin [95 % interval] | nearest fixed k, ansF1 | model - fixed [95 % interval]")
        for n in SIZES:
            for model in ("choppy", "attncut"):
                runs = [r for r in R if r["model"] == model and r["n"] == n and r["gate"]]
                if not runs:
                    continue
                am, tm, km, capped, pf, mg, mk, cnt = (np.zeros(nq) for _ in range(8))
                for r in runs:
                    keep = np.ones(nq, bool); keep[r["left out"]] = False; k = np.array(r["cuts"]); kc = np.minimum(k, CAP)
                    tr = pool[np.random.RandomState(r["seed"]).permutation(len(pool))[:n]]; cm = np.minimum(np.maximum((V[rd] >= b.fit(V[tr], C[tr])).sum(1), 1), CAP)
                    for acc, val in ((am, AF[rows, kc]), (tm, TK[rows, kc]), (km, kc), (capped, k > CAP), (pf, Cr[rows, k - 1] / Cr.max(1)), (mg, AF[rows, cm]), (mk, cm)):
                        acc += np.where(keep, val, 0.0)
                    cnt += keep
                ok = cnt > 0; am, tm, km, capped, pf, mg, mk = (np.where(ok, x / np.maximum(cnt, 1), np.nan) for x in (am, tm, km, capped, pf, mg, mk))
                kf = int(np.abs(ct - np.nanmean(tm)).argmin()) + 1; d1 = am - mg; d2 = am - AF[:, kf]; b1, b2 = np.nanmean(d1[idx], 1), np.nanmean(d2[idx], 1)
                print(f"{n:4d} {model:8s} {len(runs):4d} {100 * np.nanmean(pf):7.1f} {np.nanmean(km):6.2f} {np.nanmean(tm):6.0f} {100 * np.nanmean(capped):5.1f} {np.nanmean(am):7.4f} | {np.nanmean(mk):13.2f} {np.nanmean(mg):7.4f} | {np.nanmean(d1):+.4f} [{np.percentile(b1, 2.5):+.4f}; {np.percentile(b1, 97.5):+.4f}] | {kf:2d} {cf[kf - 1]:.4f} | {np.nanmean(d2):+.4f} [{np.percentile(b2, 2.5):+.4f}; {np.percentile(b2, 97.5):+.4f}]")


if __name__ == "__main__":
    {"cuts": cuts, "report": report}[STAGE]()
