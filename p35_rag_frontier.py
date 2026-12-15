"""Answer quality against context size: anchored rules and fixed depth at the same budget (exploratory).

Follow-up of p34, written after its result was seen: the rules fitted on passage F1 cut after one or
two passages and a generous fixed depth answered better.  Two questions on the same 1 000 HotpotQA
queries, re-ranker and reader:

* Budget sweep (no labels).  The threshold of the margin and of the range rule is set so that the mean
  number of passages on the other queries of the collection equals a budget m; it is compared with the
  fixed depth k = m.  Same mean context, different allocation across queries.
* Recall-weighted fitting.  Fixed depth, margin and range fitted on 10 labelled queries (five draws)
  with F_beta of the delivered passages, beta = 2 and 3, instead of F1.

HotpotQA answers were already examined in p34, so nothing here is a confirmation.

Usage: python p35_rag_frontier.py plan|generate|report
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import p34_rag_answers as base  # noqa: E402

W, N, NL, NQ, DRAWS, CAP, BOOT = base.W, base.N, base.NL, base.NQ, base.DRAWS, base.CAP, base.BOOT
BUDGETS, FIXED_K, BETAS = (2, 3, 4, 5, 7, 10), (1, 2, 3, 4, 5, 7, 10, 15, 20), (2, 3)


def plan():
    import pandas as pd
    cand = pd.read_csv(base.CAND, dtype={"query_id": str, "doc_name": str}); qid, S, Y = [], [], []
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            qid.append(q); S.append(det[o]); Y.append(y)
    S, Y = np.stack(S), np.stack(Y); n = len(S); perm = np.random.RandomState(0).permutation(n); ev, rest = perm[:NQ], perm[NQ:]
    old = json.load(open(W / "plan.json")); assert [q["qid"] for q in old["queries"]] == [qid[i] for i in ev]
    V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; hits = np.cumsum(Y, 1); R = Y.sum(1, keepdims=True); k = np.arange(1, N + 1)
    cuts = {f"k={m}": np.full(NQ, m) for m in FIXED_K}; info = {}
    for r in ("margin", "range"):
        for m in BUDGETS:
            T = np.unique(V[r][rest]); mean_k = np.array([np.maximum((V[r][rest] >= t).sum(1), 1).mean() for t in np.quantile(T, np.linspace(0, 1, 4000))]); grid = np.quantile(T, np.linspace(0, 1, 4000))
            t = grid[np.abs(mean_k - m).argmin()]; cuts[f"{r}@{m}"] = np.maximum((V[r][ev] >= t).sum(1), 1); info[f"{r}@{m}"] = float(t)
    for b in BETAS:
        C = (1 + b * b) * hits / (k + b * b * R)
        for d in range(DRAWS):
            tr = rest[np.random.RandomState(d).permutation(len(rest))[:NL]]; cuts[f"fixed-F{b}#{d}"] = np.full(NQ, int(C[tr].mean(0).argmax()) + 1)
            for r in ("margin", "range"):
                cuts[f"{r}-F{b}#{d}"] = np.maximum((V[r][ev] >= base.fit(V[r][tr], C[tr])).sum(1), 1)
    rel_ranks = [list(map(int, np.flatnonzero(Y[i]) + 1)) for i in ev]
    json.dump({"thresholds": info, "cuts": {r: c.tolist() for r, c in cuts.items()}, "qids": [qid[i] for i in ev], "rel_ranks": rel_ranks}, open(W / "plan35.json", "w"))
    for r, c in cuts.items():
        print(f"  {r:14s} mean cut {c.mean():6.2f}  capped at {CAP}: {100 * (c > CAP).mean():5.1f} %")
    done = {(a["qid"], a["k"]) for a in map(json.loads, open(W / "answers.jsonl"))}; jobs = {(q, min(int(x), CAP)) for c in cuts.values() for q, x in zip([qid[i] for i in ev], c)}
    print(len(jobs - done), "new generations,", len(jobs & done), "already available")


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(W / "plan.json")); T = json.load(open(W / "texts.json")); P35 = json.load(open(W / "plan35.json")); Q = {q["qid"]: q for q in P["queries"]}; out = W / "answers.jsonl"
    done = {(r["qid"], r["k"]) for r in map(json.loads, open(out))}
    jobs = sorted({(q, min(int(x), CAP)) for c in P35["cuts"].values() for q, x in zip(P35["qids"], c)} - done, key=lambda x: x[1]); print(len(jobs), "generations to do", flush=True)
    tok = AutoTokenizer.from_pretrained(base.READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(base.READER, dtype=torch.float16).cuda().eval(); b = 0
    with open(out, "a") as f:
        while b < len(jobs):
            size = 8 if jobs[b][1] <= 10 else 1; batch = jobs[b:b + size]; b += size
            text = [tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": base.prompt(Q[q]["question"], [T[d] for d in Q[q]["docs"][:k]])}], tokenize=False, add_generation_prompt=True) for q, k in batch]
            enc = tok(text, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 400 < size:
                print(b, "of", len(jobs), "passages", batch[0][1], flush=True)


def report():
    import pandas as pd
    P = json.load(open(W / "plan.json")); P35 = json.load(open(W / "plan35.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / "answers.jsonl"))}
    gold = pd.read_parquet(next((Path.home() / ".cache" / "huggingface" / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
    g = [gold[q["orig"]] for q in P["queries"]]; names = sorted({r.split("#")[0] for r in P35["cuts"]}, key=lambda r: (r.split("=")[0].split("@")[0].split("-")[0], len(r), r)); M = {m: {} for m in ("f1", "k", "tokens", "both")}
    for r in names:
        keys = [c for c in P35["cuts"] if c.split("#")[0] == r]; f1 = np.zeros(NQ); kk = np.zeros(NQ); tk = np.zeros(NQ); both = np.zeros(NQ)
        for key in keys:
            for j, (q, x) in enumerate(zip(P35["qids"], P35["cuts"][key])):
                k = min(int(x), CAP); a = A[(q, k)]; f1[j] += base.answer_f1(a["answer"], g[j]); kk[j] += k; tk[j] += a["tokens"]; both[j] += all(x <= k for x in P35["rel_ranks"][j])
        for m, v in (("f1", f1), ("k", kk), ("tokens", tk), ("both", both)):
            M[m][r] = v / len(keys)
    print(f"HotpotQA, {NQ} queries, reader {base.READER}, re-ranker MiniLM-L6, cuts capped at {CAP}\n{'rule':14s} {'answer F1':>10s} {'passages':>9s} {'tokens':>8s} {'all relevant delivered':>23s}")
    for r in names:
        print(f"{r:14s} {M['f1'][r].mean():10.4f} {M['k'][r].mean():9.2f} {M['tokens'][r].mean():8.0f} {M['both'][r].mean():23.3f}")
    idx = np.random.RandomState(0).randint(0, NQ, (BOOT, NQ))

    def test(a, b):
        d = M["f1"][a] - M["f1"][b]; boot = d[idx].mean(1); p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
        return f"{a:12s} - {b:10s}: answer F1 {d.mean():+.4f} [{np.percentile(boot, 2.5):+.4f}; {np.percentile(boot, 97.5):+.4f}], p={p:.4f}; tokens {M['tokens'][a].mean() - M['tokens'][b].mean():+.0f}; all relevant delivered {M['both'][a].mean() - M['both'][b].mean():+.3f}"
    print("\nsame budget: anchored rule against fixed depth (paired bootstrap, not corrected for the 12 comparisons)")
    for r in ("range", "margin"):
        for m in BUDGETS:
            print("  " + test(f"{r}@{m}", f"k={m}"))
    print("\nrecall-weighted fitting with 10 labelled queries (mean over five draws)")
    for b in BETAS:
        for r in ("range", "margin"):
            print("  " + test(f"{r}-F{b}", f"fixed-F{b}")); print("  " + test(f"{r}-F{b}", "k=5"))


if __name__ == "__main__":
    {"plan": plan, "generate": generate, "report": report}[ARGS[0]]()
