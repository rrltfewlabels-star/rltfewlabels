"""Answer quality under each cut-off rule on Natural Questions (implements p40_PREESPECIFICACION.md).

Second collection for the question of p34 and p36.  BEIR NQ queries are matched by normalised question
text with the validation split of NQ-open, which gives the list of accepted short answers.  Stages:

  plan      (pandas; needs the pool with passage text) queries, cuts of every rule, texts, answers
  generate  (torch)  answers for every distinct (query, number of passages); resumable
  report    (pandas) answer F1 against the best matching accepted answer, context size, tests

The working directory is ~/replica_cohen/rag_nq; the reader is set with the environment variable READER.

Usage: python p40_rag_nq.py plan|generate|report
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_DIR", "rag_nq"); sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
import p34_rag_answers as base  # noqa: E402

H, W, N, NL, NQ, DRAWS, CAP, BOOT = base.H, base.W, base.N, base.NL, base.NQ, base.DRAWS, base.CAP, base.BOOT
CAND = H / "ood2" / "out_minilm6" / "nq_s1_candidates.csv"; POOL = H / "ood2" / "pools" / "nq"
TEXT = next((p for p in (H / "ood2" / "pools_text" / "nq" / "pool_top200.jsonl", POOL / "pool_top200.jsonl") if p.exists()), None)
BUDGETS, FIXED_K, FITTED = (2, 3, 5, 10), (1, 2, 3, 5, 10, 20), ("fixed", "margin", "range")


def plan():
    import pandas as pd
    gold_file = next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--google-research-datasets--nq_open/snapshots/*/nq_open/validation-*.parquet"))
    G = pd.read_parquet(gold_file); gold = {base.norm(q): [str(a) for a in ans] for q, ans in zip(G["question"], G["answer"])}
    queries = json.load(open(POOL / "queries.json")); cand = pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}); qid, S, Y, D = [], [], [], []; unmatched = 0
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            qid.append(q); S.append(det[o]); Y.append(y); D.append(g["doc_name"].to_numpy()[o][:CAP]); unmatched += base.norm(queries[q]) not in gold
    S, Y = np.stack(S), np.stack(Y); n = len(S); has = np.array([base.norm(queries[q]) in gold for q in qid])
    order = np.random.RandomState(0).permutation(n); ev = np.array([i for i in order if has[i]][:NQ]); rest = np.array([i for i in order if i not in set(ev)])
    hits = np.cumsum(Y, 1); R = Y.sum(1, keepdims=True); C = 2 * hits / (np.arange(1, N + 1) + R); V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    cuts = {"none": np.zeros(NQ, int), "oracle": C[ev].argmax(1) + 1, "maxgap": g[ev] + 1, "adaptive-k": np.minimum(g[ev] + 6, N)}; cuts.update({f"k={m}": np.full(NQ, m) for m in FIXED_K}); par = []
    for r in ("margin", "range"):
        grid = np.quantile(np.unique(V[r][rest]), np.linspace(0, 1, 4000)); mean_k = np.array([np.maximum((V[r][rest] >= t).sum(1), 1).mean() for t in grid])
        for m in BUDGETS:
            cuts[f"{r}@{m}"] = np.maximum((V[r][ev] >= grid[np.abs(mean_k - m).argmin()]).sum(1), 1)
    for d in range(DRAWS):
        tr = rest[np.random.RandomState(d).permutation(len(rest))[:NL]]; kf = int(C[tr].mean(0).argmax()) + 1; cuts[f"fixed#{d}"] = np.full(NQ, kf); p = {"draw": d, "fixed": kf}
        for r in ("margin", "range"):
            t = base.fit(V[r][tr], C[tr]); cuts[f"{r}#{d}"] = np.maximum((V[r][ev] >= t).sum(1), 1); p[r] = float(t)
        par.append(p)
    need = {(qid[i], d) for i in ev for d in D[i]}; texts = {}
    for line in open(TEXT):
        r = json.loads(line)
        if (r["query_id"], r["pid"]) in need:
            texts[r["pid"]] = r["text"]
    out = {"fitted": par, "cuts": {r: c.tolist() for r, c in cuts.items()}, "queries": [{"qid": qid[i], "question": queries[qid[i]], "gold": gold[base.norm(queries[qid[i]])], "docs": list(D[i]),
                                                                                         "rel_ranks": list(map(int, np.flatnonzero(Y[i]) + 1)), "passage_f1": {r: (float(C[i, c[j] - 1]) if c[j] > 0 else 0.0) for r, c in cuts.items()}} for j, i in enumerate(ev)]}
    W.mkdir(exist_ok=True); json.dump(out, open(W / "plan_nq.json", "w")); json.dump(texts, open(W / "texts_nq.json", "w"))
    print(f"{n} queries with a relevant candidate, {unmatched} without an NQ-open match; {len(ev)} sampled; {len(texts)} passages; thresholds: {par}")
    print("relevant passages among the candidates per sampled query:", {int(k): int(v) for k, v in zip(*np.unique(Y[ev].sum(1), return_counts=True))})
    for r, c in cuts.items():
        print(f"  {r:12s} mean cut {np.mean(c):6.2f}  capped at {CAP}: {100 * np.mean(np.array(c) > CAP):5.1f} %  passage F1 {np.mean([q['passage_f1'][r] for q in out['queries']]):.3f}")


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(W / "plan_nq.json")); T = json.load(open(W / "texts_nq.json")); Q = {q["qid"]: q for q in P["queries"]}; out = W / "answers.jsonl"
    done = {(r["qid"], r["k"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = sorted({(q["qid"], min(int(x), CAP)) for c in P["cuts"].values() for q, x in zip(P["queries"], c)} - done, key=lambda x: x[1]); print(len(jobs), "generations to do", flush=True)
    tok = AutoTokenizer.from_pretrained(base.READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(base.READER, dtype=torch.float16).cuda().eval(); b = 0
    with open(out, "a") as f:
        while b < len(jobs):
            size = 8 if jobs[b][1] <= 5 else (2 if jobs[b][1] <= 10 else 1); batch = jobs[b:b + size]; b += size
            text = [tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": base.prompt(Q[q]["question"], [{"title": "", "text": T[d]} for d in Q[q]["docs"][:k]]).replace("] : ", "] ")}], tokenize=False, add_generation_prompt=True) for q, k in batch]
            enc = tok(text, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 400 < size:
                print(b, "of", len(jobs), "passages", batch[0][1], flush=True)


def report():
    P = json.load(open(W / "plan_nq.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / "answers.jsonl"))}; names = sorted({r.split("#")[0] for r in P["cuts"]}); M = {m: {} for m in ("f1", "em", "k", "tokens", "all", "pf1")}
    for r in names:
        keys = [c for c in P["cuts"] if c.split("#")[0] == r]; v = {m: np.zeros(NQ) for m in M}
        for key in keys:
            for j, (q, x) in enumerate(zip(P["queries"], P["cuts"][key])):
                k = min(int(x), CAP); a = A[(q["qid"], k)]; v["f1"][j] += max(base.answer_f1(a["answer"], g) for g in q["gold"]); v["em"][j] += any(base.norm(a["answer"]) == base.norm(g) for g in q["gold"])
                v["k"][j] += k; v["tokens"][j] += a["tokens"]; v["all"][j] += all(x <= k for x in q["rel_ranks"]); v["pf1"][j] += q["passage_f1"][key]
        for m in M:
            M[m][r] = v[m] / len(keys)
    print(f"Natural Questions, {NQ} queries, reader {base.READER}, re-ranker MiniLM-L6, cuts capped at {CAP}\n{'rule':12s} {'answer F1':>10s} {'exact':>7s} {'passages':>9s} {'tokens':>8s} {'all relevant':>13s} {'passage F1':>11s}")
    for r in sorted(names, key=lambda r: M["k"][r].mean()):
        print(f"{r:12s} {M['f1'][r].mean():10.4f} {M['em'][r].mean():7.4f} {M['k'][r].mean():9.2f} {M['tokens'][r].mean():8.0f} {M['all'][r].mean():13.3f} {M['pf1'][r].mean():11.4f}")
    idx = np.random.RandomState(0).randint(0, NQ, (BOOT, NQ)); res = []

    def test(a, b):
        d = M["f1"][a] - M["f1"][b]; boot = d[idx].mean(1); return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    primary = [("range", "fixed"), ("margin", "fixed"), ("k=10", "range"), ("range@5", "k=5")]; ps = [test(a, b) for a, b in primary]; order = np.argsort([p[3] for p in ps]); adj = [0.0] * 4; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (4 - rank) * ps[i][3])); adj[i] = run
    print("\nprimary tests, mean difference in answer F1 [95 % bootstrap interval], p, Holm-adjusted p over the four")
    for (a, b), (o, lo, hi, p), h in zip(primary, ps, adj):
        print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, Holm p={h:.4f}")
    print("secondary")
    for a, b in [("range", "k=5"), ("margin", "k=5"), ("k=5", "fixed"), ("k=10", "k=5"), ("k=20", "k=10"), ("range@2", "k=2"), ("range@3", "k=3"), ("range@10", "k=10"), ("margin@5", "k=5"), ("oracle", "k=10"), ("range", "maxgap"), ("range", "none")]:
        o, lo, hi, p = test(a, b); print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}")


if __name__ == "__main__":
    {"plan": plan, "generate": generate, "report": report}[ARGS[0]]()
