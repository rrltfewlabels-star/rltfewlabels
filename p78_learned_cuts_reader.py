"""Answers of the reader with the cuts of Choppy and of the adapted AttnCut (implements p78_NOTA_2026-12-15.md; exploratory).

Stage cuts trains each stored run again with its stored recipe and records the cut of every test query, with a gate
on the stored test F1.  Stage report looks the cuts up in the stored answers of the readers.

Usage: RR=minilm6|bgem3 python p78_learned_cuts_reader.py cuts --device cuda
       RR=minilm6|bgem3 python p78_learned_cuts_reader.py report
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

STAGE = sys.argv[1]; DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"; RR = os.environ.get("RR", "minilm6")
LIMIT = int(os.environ.get("LIMIT", "0")); sys.argv = [sys.argv[0], "train", "--device", DEVICE]
import p59_choppy_cv as c  # noqa: E402
import p65_attncut_cv as a  # noqa: E402

b = c.b; HERE = Path(__file__).resolve().parent; H = b.H; N, CAP, BOOT = b.N, 30, 10000
NAMES = (("ood2", "hotpotqa"), ("ood2", "nq")); SIZES = (10, 30, 100, 300); OUTDIR = "out_minilm6" if RR == "minilm6" else "out_bgem3"
CUTS = HERE / "out" / f"p78_cuts_{RR}.jsonl"


def load_ids(path):
    """Query ids in the order in which p51 loads the queries."""
    import pandas as pd
    cand = pd.read_csv(path, dtype={"query_id": str, "doc_name": str}); ids = []
    for q, g in cand.groupby("query_id", sort=False):
        if len(g) == N and (g["rel"].to_numpy() >= 1).sum() > 0:
            ids.append(q)
    return ids


def choppy_cuts(CH, X, C, Xev, seed, lr, epoch):
    """Trains as p59 does and returns the cut index of every evaluation query at the given epoch."""
    import torch
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE); cc = torch.tensor(C, dtype=torch.float32, device=DEVICE); xt = torch.tensor((Xev - mu) / sd, dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed); m = CH.Choppy(X.shape[-1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=lr); g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, epoch + 1):
        order = torch.randperm(len(x), generator=g).to(DEVICE) if len(x) > b.BATCH else torch.arange(len(x), device=DEVICE)
        for i in range(0, len(x), b.BATCH):
            s = order[i:i + b.BATCH]; opt.zero_grad(); loss = -(m(x[s]) * cc[s]).sum(-1).mean(); loss.backward(); opt.step()
        if ep in b.CHECK:
            m.eval()
            with torch.no_grad():
                k = torch.cat([m(xt[i:i + 500]).argmax(-1) for i in range(0, len(xt), 500)]).cpu().numpy()
            m.train()
    return k


def attncut_cuts(X, C, Xev, seed, lr, epoch):
    """Trains as p65 does and returns the cut index of every evaluation query at the given epoch."""
    import torch
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-8
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEVICE); q = torch.softmax(torch.tensor(C, dtype=torch.float32, device=DEVICE) / a.TAU, -1); xt = torch.tensor((Xev - mu) / sd, dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed); m = a.model(X.shape[-1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=lr); g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, epoch + 1):
        order = torch.randperm(len(x), generator=g).to(DEVICE); total = 0.0
        for i in range(0, len(x), a.BATCH):
            s = order[i:i + a.BATCH]; opt.zero_grad(); loss = -(m(x[s]) * q[s]).sum(-1).mean(); loss.backward(); opt.step(); total += float(loss.detach()) * len(s)
        if ep in b.CHECK:
            m.eval()
            with torch.no_grad():
                k = torch.cat([m(xt[i:i + 500]).argmax(-1) for i in range(0, len(xt), 500)]).cpu().numpy()
            m.train()
    return k


def stored():
    """Recipe and stored test F1 of every run: Choppy as run by p59, AttnCut with the tie-breaking rule of the plan."""
    out = {}
    for r in map(json.loads, open(HERE / "out" / f"p59_choppy_cv_{RR}.jsonl")):
        out[("choppy", r["collection"], r["n"], r["seed"])] = (r["chosen lr"], r["chosen epoch"], r["choppy-shape, cross-validated"])
    for r in map(json.loads, open(HERE / "out" / f"p65_attncut_cv_{RR}.jsonl")):
        val = {(float(k.split("/")[0]), int(k.split("/")[1])): x for k, x in r["validation"].items()}; test = {(float(k.split("/")[0]), int(k.split("/")[1])): x for k, x in r["test checkpoints"].items()}
        lr, ep = max(val, key=lambda x: (round(val[x], 9), -x[1], -x[0])); out[("attncut", r["collection"], r["n"], r["seed"])] = (lr, ep, test[(lr, ep)])
    return out


def cuts():
    spec = importlib.util.spec_from_file_location("choppy_orig", HERE.parent / "bc-rag-cohen-repro-pakdd2027" / "experiments" / "choppy_cutoff_n18.py"); CH = importlib.util.module_from_spec(spec); spec.loader.exec_module(CH)
    ST = stored(); done = {(r["model"], r["collection"], r["n"], r["seed"]) for r in map(json.loads, open(CUTS))} if CUTS.exists() else set(); count = 0
    for root, name in NAMES:
        path = H / root / OUTDIR / f"{name}_s1_candidates.csv"; S, C = b.load(path); ids = load_ids(path); assert len(ids) == len(S)
        perm = np.random.RandomState(0).permutation(len(S)); te, pool = perm[:b.NTEST], perm[b.NTEST:]; X = b.shape(S)["choppy-shape"]
        plan = [q["qid"] for q in json.load(open(H / "ragv" / f"{name}__{RR}" / "plan.json"))["queries"]]
        assert [ids[i] for i in te] == plan, "the test queries of the learned models must be the questions of the reader study, in the same order"
        print(f"{name} {RR}: the 1 000 test queries are the questions of the reader study; {len(pool)} queries in the training pool", flush=True)
        for n in SIZES:
            for seed in b.SEEDS:
                tr = pool[np.random.RandomState(seed).permutation(len(pool))[:n]]
                for model in ("choppy", "attncut"):
                    if (model, name, n, seed) in done:
                        continue
                    lr, ep, f1 = ST[(model, name, n, seed)]; t0 = time.time()
                    k = choppy_cuts(CH, X[tr], C[tr], X[te], seed, lr, ep) if model == "choppy" else attncut_cuts(X[tr], C[tr], X[te], seed, lr, ep)
                    got = float(C[te][np.arange(len(te)), k].mean()); ok = abs(got - f1) < 1e-9
                    with open(CUTS, "a") as f:
                        f.write(json.dumps({"model": model, "collection": name, "n": n, "seed": seed, "lr": lr, "epoch": ep, "stored": f1, "reproduced": got, "gate": bool(ok), "cuts": [int(x) + 1 for x in k]}) + "\n")
                    print(f"  {model:8s} n={n:3d} seed={seed} recipe {lr:g}/{ep}: reproduced {got:.9f} | stored {f1:.9f} | gate {'PASS' if ok else 'FAIL'} | {time.time() - t0:.0f} s", flush=True)
                    count += 1
                    if LIMIT and count >= LIMIT:
                        return
    print("P78_CUTS_DONE", RR, flush=True)


def report():
    import p34_rag_answers as base
    R = [json.loads(l) for l in open(CUTS)]; idx = None
    print(f"re-ranker {RR}: {len(R)} runs, {sum(r['gate'] for r in R)} pass the gate; failed: {[(r['model'], r['collection'], r['n'], r['seed']) for r in R if not r['gate']]}")
    for root, name in NAMES:
        path = H / root / OUTDIR / f"{name}_s1_candidates.csv"; S, C = b.load(path); perm = np.random.RandomState(0).permutation(len(S)); te, pool = perm[:b.NTEST], perm[b.NTEST:]; V = b.views(S)["margin"]
        P = json.load(open(H / "ragv" / f"{name}__{RR}" / "plan.json"))["queries"]; nq = len(P); rows = np.arange(nq); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
        for tag in ("qwen7b", "phi35", "qwen14b"):
            f = H / "ragv" / f"{name}__{RR}" / f"answers_{tag}.jsonl"
            if not f.exists():
                continue
            A = {(r["qid"], r["k"]): r for r in map(json.loads, open(f))}
            AF = np.array([[max(base.answer_f1(A[(q["qid"], m)]["answer"], x) for x in q["gold"]) for m in range(CAP + 1)] for q in P]); TK = np.array([[A[(q["qid"], m)]["tokens"] for m in range(CAP + 1)] for q in P], float)
            cf, ct = AF[:, 1:].mean(0), TK[:, 1:].mean(0)
            print(f"\n{name}, re-ranker {RR}, reader {tag}; fixed depth 10: {cf[9]:.4f} at {ct[9]:.0f} tokens")
            print(f"{'n':>4s} {'model':8s} runs {'passF1%':>7s} {'pass.':>6s} {'tokens':>6s} {'cap%':>5s} {'ansF1':>7s} | margin: {'pass.':>5s} {'ansF1':>7s} | model - margin [95 % interval] | nearest fixed k, ansF1 | model - fixed [95 % interval]")
            for n in SIZES:
                for model in ("choppy", "attncut"):
                    runs = [r for r in R if r["model"] == model and r["collection"] == name and r["n"] == n and r["gate"]]
                    if not runs:
                        continue
                    am, tm, km, capped, pf, mg, mk = (np.zeros(nq) for _ in range(7))
                    for r in runs:
                        k = np.array(r["cuts"]); kc = np.minimum(k, CAP); am += AF[rows, kc]; tm += TK[rows, kc]; km += kc; capped += (k > CAP); pf += C[te][rows, k - 1] / C[te].max(1)
                        tr = pool[np.random.RandomState(r["seed"]).permutation(len(pool))[:n]]; cm = np.minimum(np.maximum((V[te] >= b.fit(V[tr], C[tr])).sum(1), 1), CAP); mg += AF[rows, cm]; mk += cm
                    am, tm, km, capped, pf, mg, mk = (x / len(runs) for x in (am, tm, km, capped, pf, mg, mk))
                    kf = int(np.abs(ct - tm.mean()).argmin()) + 1; d1 = am - mg; d2 = am - AF[:, kf]; b1, b2 = d1[idx].mean(1), d2[idx].mean(1)
                    print(f"{n:4d} {model:8s} {len(runs):4d} {100 * C[te][rows, 0].size and 100 * pf.mean():7.1f} {km.mean():6.2f} {tm.mean():6.0f} {100 * capped.mean():5.1f} {am.mean():7.4f} | {mk.mean():13.2f} {mg.mean():7.4f} | {d1.mean():+.4f} [{np.percentile(b1, 2.5):+.4f}; {np.percentile(b1, 97.5):+.4f}] | {kf:2d} {cf[kf - 1]:.4f} | {d2.mean():+.4f} [{np.percentile(b2, 2.5):+.4f}; {np.percentile(b2, 97.5):+.4f}]")


if __name__ == "__main__":
    {"cuts": cuts, "report": report}[STAGE]()
