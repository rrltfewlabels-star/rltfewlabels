"""Answer quality of a small language model under each cut-off rule (implements p34_PREESPECIFICACION.md).

Three stages, each run with the environment that has its dependency:

  plan      (pandas)    samples the 1 000 evaluation queries, fits the thresholds on five draws of 10
                        labelled queries and writes the cut of every rule and the passages needed.
  texts     (pyserini)  reads the title and text of those passages from the prebuilt BEIR index.
  generate  (torch)     answers every distinct (query, number of passages) with the reader; resumable.
  report    (pandas)    answer F1, exact match, context size and the pre-specified tests.

The reader and the working directory under ~/replica_cohen can be changed with the environment
variables READER and RAG_DIR (used by p36).

Usage: python p34_rag_answers.py plan|texts|generate|report
"""
import collections
import json
import re
import string
import sys
from pathlib import Path

import numpy as np

H = Path.home() / "replica_cohen"; W = H / __import__("os").environ.get("RAG_DIR", "rag"); N, NL, NQ, DRAWS, CAP, BOOT = 200, 10, 1000, 5, 30, 10000
CAND = H / "ood2" / "out_minilm6" / "hotpotqa_s1_candidates.csv"; POOL = H / "ood2" / "pools" / "hotpotqa"
READER = __import__("os").environ.get("READER", "Qwen/Qwen2.5-1.5B-Instruct"); FITTED = ("fixed", "margin", "range"); FREE = ("maxgap", "adaptive-k", "k=5", "k=10", "oracle", "none")
SYSTEM = "You answer questions using the passages provided. Reply with the short answer only: a name, a number, a date, yes or no. Do not explain."


def fit(V, C):
    T = np.unique(V)[::-1]; k = np.maximum(np.stack([np.searchsorted(-v, -T, side="right") for v in V]), 1)
    return T[np.take_along_axis(C, k - 1, 1).mean(0).argmax()]


def plan():
    import pandas as pd
    cand = pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}); qid, S, C, D = [], [], [], []
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        if y.sum() > 0:
            hits = np.cumsum(y); qid.append(q); S.append(det[o]); C.append(2 * hits / (np.arange(1, N + 1) + y.sum())); D.append(g["doc_name"].to_numpy()[o][:CAP])
    S, C = np.stack(S), np.stack(C); n = len(S); perm = np.random.RandomState(0).permutation(n); ev, rest = perm[:NQ], perm[NQ:]
    V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; g = (S[:, :-1] - S[:, 1:])[:, :180].argmax(1)
    cuts = {"maxgap": g[ev] + 1, "adaptive-k": np.minimum(g[ev] + 6, N), "k=5": np.full(NQ, 5), "k=10": np.full(NQ, 10), "oracle": C[ev].argmax(1) + 1, "none": np.zeros(NQ, int)}; fitted = []
    for d in range(DRAWS):
        tr = rest[np.random.RandomState(d).permutation(len(rest))[:NL]]; kf = int(C[tr].mean(0).argmax()) + 1; cuts[f"fixed#{d}"] = np.full(NQ, kf); par = {"draw": d, "fixed": kf}
        for r in ("margin", "range"):
            t = fit(V[r][tr], C[tr]); cuts[f"{r}#{d}"] = np.maximum((V[r][ev] >= t).sum(1), 1); par[r] = float(t)
        fitted.append(par)
    queries = json.load(open(POOL / "queries.json")); orig = json.load(open(POOL / "qid_map.json"))
    out = {"fitted": fitted, "queries": [{"qid": qid[i], "orig": orig[qid[i]], "question": queries[qid[i]], "docs": list(D[i]),
                                         "cuts": {r: int(c[j]) for r, c in cuts.items()}, "passage_f1": {r: (float(C[i, c[j] - 1]) if c[j] > 0 else 0.0) for r, c in cuts.items()}} for j, i in enumerate(ev)]}
    json.dump(out, open(W / "plan.json", "w")); print(f"{n} queries with a relevant candidate; {NQ} sampled; thresholds:", fitted)
    for r in list(FREE) + [f"{r}#{d}" for r in FITTED for d in range(DRAWS)]:
        print(f"  {r:12s} mean cut {cuts[r].mean():6.1f}  capped at {CAP}: {100 * (cuts[r] > CAP).mean():5.1f} %  passage F1 {np.mean([q['passage_f1'][r] for q in out['queries']]):.3f}")


def texts():
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.flat"); P = json.load(open(W / "plan.json")); need = sorted({d for q in P["queries"] for d in q["docs"]}); T = {}
    for d in need:
        raw = json.loads(s.doc(d).raw()); T[d] = {"title": raw.get("title", ""), "text": raw.get("text", raw.get("contents", ""))}
    json.dump(T, open(W / "texts.json", "w")); print(len(T), "passages; example:", T[need[0]])


def prompt(question, passages):
    ctx = "\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))
    return (f"Passages:\n{ctx}\n\n" if passages else "") + f"Question: {question}\nShort answer:"


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(W / "plan.json")); T = json.load(open(W / "texts.json")); done = {}
    out = W / "answers.jsonl"
    if out.exists():
        done = {(r["qid"], r["k"]) for r in map(json.loads, open(out))}
    tok = AutoTokenizer.from_pretrained(READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(READER, torch_dtype=torch.float16).cuda().eval()
    jobs = sorted({(q["qid"], min(k, CAP)) for q in P["queries"] for k in q["cuts"].values()} - set(done), key=lambda x: x[1]); Q = {q["qid"]: q for q in P["queries"]}
    print(len(jobs), "generations to do,", len(done), "done", flush=True)
    with open(out, "a") as f:
        b = 0
        while b < len(jobs):
            size = 8 if jobs[b][1] <= 10 else 1; batch = jobs[b:b + size]; b += size                         # long contexts one at a time (6 GB GPU)
            text = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(Q[q]["question"], [T[d] for d in Q[q]["docs"][:k]])}], tokenize=False, add_generation_prompt=True) for q, k in batch]
            enc = tok(text, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 400 < size:
                print(b, "of", len(jobs), "passages", batch[0][1], flush=True)


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation)); return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def answer_f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if norm(pred) in ("yes", "no", "noanswer") or norm(gold) in ("yes", "no", "noanswer"):
        return float(norm(pred) == norm(gold))
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if common == 0 else 2 * common / (len(p) + len(g))


def report():
    import pandas as pd
    P = json.load(open(W / "plan.json")); gold = pd.read_parquet(next((Path.home() / ".cache" / "huggingface" / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
    A = {(r["qid"], r["k"]): r for r in map(json.loads, open(W / "answers.jsonl"))}; rules = list(FREE) + list(FITTED); M = {m: {r: np.zeros(NQ) for r in rules} for m in ("f1", "em", "has", "k", "tokens", "pf1")}
    for j, q in enumerate(P["queries"]):
        g = gold[q["orig"]]
        for r in rules:
            keys = [r] if r in FREE else [f"{r}#{d}" for d in range(DRAWS)]
            for key in keys:
                k = min(q["cuts"][key], CAP); a = A[(q["qid"], k)]; w = 1 / len(keys)
                M["f1"][r][j] += w * answer_f1(a["answer"], g); M["em"][r][j] += w * (norm(a["answer"]) == norm(g)); M["has"][r][j] += w * (norm(g) in norm(a["answer"]))
                M["k"][r][j] += w * k; M["tokens"][r][j] += w * a["tokens"]; M["pf1"][r][j] += w * q["passage_f1"][key]
    print(f"HotpotQA, {NQ} queries, reader {READER}, re-ranker MiniLM-L6, cuts capped at {CAP} passages")
    print(f"{'rule':12s} {'answer F1':>10s} {'exact':>7s} {'contains':>9s} {'passages':>9s} {'tokens':>8s} {'passage F1':>11s}")
    for r in rules:
        print(f"{r:12s} {M['f1'][r].mean():10.4f} {M['em'][r].mean():7.4f} {M['has'][r].mean():9.4f} {M['k'][r].mean():9.2f} {M['tokens'][r].mean():8.0f} {M['pf1'][r].mean():11.4f}")
    rng = np.random.RandomState(0); idx = rng.randint(0, NQ, (BOOT, NQ)); res = {}

    def test(a, b, m="f1"):
        d = M[m][a] - M[m][b]; boot = d[idx].mean(1); p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
        return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), p
    print("\nmean difference in answer F1 [95 % bootstrap interval], p")
    for lab, a, b in [("PRIMARY A", "range", "fixed"), ("PRIMARY B", "margin", "fixed")] + [("secondary", a, b) for a in ("range", "margin") for b in ("k=5", "k=10", "maxgap", "adaptive-k")] + [("secondary", "fixed", "k=5"), ("reference", "oracle", "range"), ("reference", "range", "none")]:
        res[(a, b)] = test(a, b); o, lo, hi, p = res[(a, b)]; print(f"  {lab:10s} {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}")
    pa, pb = res[("range", "fixed")][3], res[("margin", "fixed")][3]; ha, hb = (min(1, 2 * pa), max(min(1, 2 * pa), pb)) if pa <= pb else (max(min(1, 2 * pb), pa), min(1, 2 * pb))
    print(f"  Holm-adjusted p of the two primary tests: A {ha:.4f}, B {hb:.4f}")
    print("\nexact match, same comparisons")
    for a, b in (("range", "fixed"), ("margin", "fixed"), ("range", "k=5"), ("range", "k=10")):
        o, lo, hi, p = test(a, b, "em"); print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}")
    print("\nanswer F1 by stratum of passage F1 relative to fixed depth (queries, rule mean, fixed mean)")
    for r in ("range", "margin"):
        d = M["pf1"][r] - M["pf1"]["fixed"]
        for name, sel in (("passage F1 higher", d > 1e-9), ("equal", np.abs(d) <= 1e-9), ("lower", d < -1e-9)):
            print(f"  {r:7s} {name:18s} {sel.sum():5d} {M['f1'][r][sel].mean() if sel.any() else float('nan'):.4f} {M['f1']['fixed'][sel].mean() if sel.any() else float('nan'):.4f}")


if __name__ == "__main__":
    W.mkdir(exist_ok=True); {"plan": plan, "texts": texts, "generate": generate, "report": report}[sys.argv[1]]()
