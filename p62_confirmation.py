"""Confirmation on unseen HotpotQA questions: margin threshold, fixed depth and token prefix at comparable prompt tokens
(implements p62_PREESPECIFICACION.md).

Stages, each run where its dependency is available:

  prepare   (pandas)    the 6 285 questions that no reader has answered, with the first 30 passages of the re-ranker
  texts     (pyserini)  title and text of those passages from the prebuilt BEIR index
  freeze    (pandas)    margin and token budget fixed on the 1 000 earlier questions; writes p62_frozen.json
  gate      (tokenizer) prompt tokens of stored (question, depth) pairs of p49 recomputed and compared
  generate  (torch)     prompt tokens for every depth, the cut of every policy, and one answer per distinct cut; resumable
  report    (pandas)    answer F1 of every policy and the pre-specified tests

The re-ranker is the second argument (bgem3 or minilm6); the reader comes from the environment variable READER.

Usage: READER=... python p62_confirmation.py prepare|texts|freeze|gate|generate|report bgem3|minilm6
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE, RR = sys.argv[1], sys.argv[2]; sys.argv = [sys.argv[0], "report", "hotpotqa", RR]
import p49_rag_variants as v  # noqa: E402

base, H, CAP, BOOT, BUDGETS = v.base, v.H, v.CAP, v.BOOT, (8, 10); HERE = Path(__file__).resolve().parent
W = H / "p62" / f"hotpotqa__{RR}"; FROZEN = HERE / "p62_frozen.json"; SHORT = v.SHORT[v.READER]; ANSWERS = W / f"answers_{SHORT}.jsonl"; TOKENS = W / f"tokens_{SHORT}.json"


def prepare():
    import pandas as pd
    cand = pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}); G = v.ranked(cand); qid = [q for q, g in cand.groupby("query_id", sort=False) if (g["rel"] >= 1).any()]
    perm = np.random.RandomState(0).permutation(len(qid)); old = json.load(open(v.W / "plan.json"))["queries"]; assert [qid[i] for i in perm[:1000]] == [q["qid"] for q in old], "the first 1 000 of the permutation must be the earlier questions"
    queries = json.load(open(base.POOL / "queries.json")); orig = json.load(open(base.POOL / "qid_map.json"))
    g = pd.read_parquet(next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
    Q = [{"qid": qid[i], "question": queries[qid[i]], "gold": [str(g[orig[qid[i]]])], "docs": list(G[qid[i]][0][:CAP]), "dist": [float(x) for x in (G[qid[i]][1][0] - G[qid[i]][1][:CAP])]} for i in perm[1000:]]
    assert not {q["qid"] for q in Q} & {q["qid"] for q in old} and all(q["gold"][0] for q in Q)
    W.mkdir(parents=True, exist_ok=True); json.dump({"queries": Q}, open(W / "plan.json", "w")); print(f"{RR}: {len(Q)} new questions, none among the 1 000 earlier ones; {len({d for q in Q for d in q['docs']})} distinct passages")


def texts():
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.flat"); P = json.load(open(W / "plan.json")); need = sorted({d for q in P["queries"] for d in q["docs"]}); T = {}
    for d in need:
        raw = json.loads(s.doc(d).raw()); T[d] = {"title": raw.get("title", ""), "text": raw.get("text", raw.get("contents", ""))}
    json.dump(T, open(W / "texts.json", "w")); print(f"{RR}: {len(T)} passages written")


def policies(dist, tok, fr):
    """Cut of every policy for one question: dist and tok are indexed by depth - 1 (depths 1 to CAP)."""
    c = {f"fixed {m}": m for m in (8, 9, 10)}
    for m in BUDGETS:
        c[f"margin({m})"] = max(int((np.asarray(dist) <= fr[str(m)]["delta"]).sum()), 1); c[f"prefix({m})"] = max(int((np.asarray(tok) <= fr[str(m)]["budget"]).sum()), 1)
    return c


def freeze():
    import pandas as pd
    P = json.load(open(v.W / "plan.json")); A = {(r["qid"], r["k"]): r["tokens"] for r in map(json.loads, open(v.ANSWERS))}; G = v.ranked(pd.read_csv(v.CAND, dtype={"query_id": str, "doc_name": str}))
    D = np.stack([G[q["qid"]][1][0] - G[q["qid"]][1][:CAP] for q in P["queries"]]); TK = np.array([[A[(q["qid"], k)] for k in range(1, CAP + 1)] for q in P["queries"]], float); out = {}
    for m in BUDGETS:
        target = TK[:, m - 1].mean(); r = {"target tokens": float(target)}
        for name, X in (("delta", D), ("budget", TK)):
            cand = np.unique(X); k = np.maximum(np.stack([np.searchsorted(x, cand, side="right") for x in X]), 1); mean = np.take_along_axis(TK, k - 1, 1).mean(0); i = int(np.abs(mean - target).argmin()); r[name] = float(cand[i]); r[f"tokens with {name}"] = float(mean[i])
        out[str(m)] = r
    F = json.load(open(FROZEN)) if FROZEN.exists() else {}; F[f"{RR}/{SHORT}"] = out; json.dump(F, open(FROZEN, "w"), indent=1, sort_keys=True)
    print(f"{RR}/{SHORT}: " + "; ".join(f"m={m}: delta {out[str(m)]['delta']:.4f}, budget {out[str(m)]['budget']:.0f}, tokens fixed {out[str(m)]['target tokens']:.0f} margin {out[str(m)]['tokens with delta']:.0f} prefix {out[str(m)]['tokens with budget']:.0f}" for m in BUDGETS))


def chat(tok, q, k, T):
    return tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": base.prompt(q["question"], [T[d] for d in q["docs"][:k]])}], tokenize=False, add_generation_prompt=True)


def gate():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(v.READER); P = json.load(open(v.W / "plan.json")); T = json.load(open(v.W / "texts.json")); A = {(r["qid"], r["k"]): r["tokens"] for r in map(json.loads, open(v.ANSWERS))}
    rs = np.random.RandomState(0); pairs = [(P["queries"][int(rs.randint(len(P["queries"])))], int(rs.randint(1, CAP + 1))) for _ in range(200)]
    same = sum(len(tok(chat(tok, q, k, T))["input_ids"]) == A[(q["qid"], k)] for q, k in pairs); print(f"gate {RR}/{SHORT}: prompt tokens equal to those stored by p49 in {same} of {len(pairs)} sampled pairs", flush=True)


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(W / "plan.json")); T = json.load(open(W / "texts.json")); fr = json.load(open(FROZEN))[f"{RR}/{SHORT}"]; limit = int(os.environ.get("LIMIT", "0")); Q = P["queries"][:limit] if limit else P["queries"]
    tok = AutoTokenizer.from_pretrained(v.READER); tok.padding_side = "left"; TKN = json.load(open(TOKENS)) if TOKENS.exists() else {}
    for j, q in enumerate(Q):
        if q["qid"] not in TKN:
            TKN[q["qid"]] = [len(x) for x in tok([chat(tok, q, k, T) for k in range(1, CAP + 1)])["input_ids"]]
            if j % 500 == 0:
                print("prompt tokens", j, "of", len(Q), flush=True)
    json.dump(TKN, open(TOKENS, "w")); done = {(r["qid"], r["k"]) for r in map(json.loads, open(ANSWERS))} if ANSWERS.exists() else set(); byq = {q["qid"]: q for q in Q}
    jobs = sorted({(q["qid"], k) for q in Q for k in policies(q["dist"], TKN[q["qid"]], fr).values()} - done, key=lambda x: x[1]); print(RR, v.READER, len(jobs), "generations to do,", len(done), "done", flush=True)
    if not jobs:
        print("GENERATION_DONE", RR, SHORT, flush=True); return
    model = AutoModelForCausalLM.from_pretrained(v.READER, dtype=torch.float16).cuda().eval(); b = 0
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    with open(ANSWERS, "a") as f:
        while b < len(jobs):
            size = 8 if jobs[b][1] <= 5 else (4 if jobs[b][1] <= 10 else (2 if jobs[b][1] <= 20 else 1)); batch = jobs[b:b + size]; b += size
            enc = tok([chat(tok, byq[q], k, T) for q, k in batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 1000 < size:
                print(b, "of", len(jobs), "passages", batch[0][1], flush=True)
    print("GENERATION_DONE", RR, SHORT, flush=True)


def load(rr):
    """Per policy: answer F1, exact match, passages and tokens of the first questions (permutation order) with every needed answer."""
    w = H / "p62" / f"hotpotqa__{rr}"; P = json.load(open(w / "plan.json"))["queries"]; fr = json.load(open(FROZEN))[f"{rr}/{SHORT}"]; TKN = json.load(open(w / f"tokens_{SHORT}.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(w / f"answers_{SHORT}.jsonl"))}
    rows = []
    for q in P:
        if q["qid"] not in TKN:
            break
        c = policies(q["dist"], TKN[q["qid"]], fr)
        if any((q["qid"], k) not in A for k in c.values()):
            break
        rows.append({p: (max(base.answer_f1(A[(q["qid"], k)]["answer"], x) for x in q["gold"]), float(any(base.norm(A[(q["qid"], k)]["answer"]) == base.norm(x) for x in q["gold"])), k, A[(q["qid"], k)]["tokens"]) for p, k in c.items()})
    return {p: np.array([r[p] for r in rows]) for p in rows[0]} if rows else {}, len(P)


def report():
    R, total = load(RR); n = len(next(iter(R.values()))); idx = np.random.RandomState(0).randint(0, n, (BOOT, n))

    def test(d):
        b = d[idx].mean(1); return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), max(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())), 1 / BOOT)
    print(f"hotpotqa, re-ranker {RR}, reader {v.READER}: {n} of {total} new questions with every answer needed (first in permutation order)\n{'policy':12s} {'answer F1':>10s} {'exact':>7s} {'passages':>9s} {'tokens':>8s}")
    for p in R:
        print(f"{p:12s} {R[p][:, 0].mean():10.4f} {R[p][:, 1].mean():7.4f} {R[p][:, 2].mean():9.2f} {R[p][:, 3].mean():8.0f}")
    prim = [("margin(8)", "fixed 8"), ("margin(8)", "prefix(8)")]; ps = [test(R[a][:, 0] - R[b][:, 0]) for a, b in prim]; hi = max(ps[0][3], ps[1][3]); lo = min(1.0, 2 * min(ps[0][3], ps[1][3])); holm = [lo if p[3] <= ps[1 - i][3] else max(lo, hi) for i, p in enumerate(ps)]
    print("answer F1, mean difference [95 % bootstrap interval], p" + (", Holm p over the two (primary tests)" if RR == "bgem3" else " (secondary, descriptive)"))
    for (a, b), (o, l, h, p), hp in zip(prim, ps, holm):
        print(f"  {a} - {b}: {o:+.4f} [{l:+.4f}; {h:+.4f}], p={p:.4f}" + (f", Holm p={hp:.4f}" if RR == "bgem3" else ""))
    ratio = R["margin(8)"][:, 3].mean() / R["fixed 8"][:, 3].mean(); print(f"cost: mean prompt tokens of margin(8) are {100 * (ratio - 1):+.1f} % of those of fixed 8 ({'within' if abs(ratio - 1) <= 0.03 else 'outside'} the 3 % band)")
    print("secondary, descriptive")
    for a, b in [("margin(8)", "fixed 9"), ("prefix(8)", "fixed 8"), ("margin(10)", "fixed 10"), ("margin(10)", "prefix(10)"), ("prefix(10)", "fixed 10")]:
        o, l, h, p = test(R[a][:, 0] - R[b][:, 0]); print(f"  {a} - {b}: {o:+.4f} [{l:+.4f}; {h:+.4f}], p={p:.4f}")
    for a, b in prim:
        o, l, h, p = test(R[a][:, 1] - R[b][:, 1]); print(f"  exact match, {a} - {b}: {o:+.4f} [{l:+.4f}; {h:+.4f}], p={p:.4f}")
    other = "minilm6" if RR == "bgem3" else "bgem3"
    if (H / "p62" / f"hotpotqa__{other}" / f"answers_{SHORT}.jsonl").exists():
        O, _ = load(other); m = min(n, len(next(iter(O.values())))) if O else 0
        if m:
            d = (R["margin(8)"][:m, 0] - R["fixed 8"][:m, 0]) - (O["margin(8)"][:m, 0] - O["fixed 8"][:m, 0]); ix = np.random.RandomState(0).randint(0, m, (BOOT, m)); b = d[ix].mean(1)
            print(f"  effect of the re-ranker, (margin(8) - fixed 8) with {RR} minus the same with {other}, {m} questions: {d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]")


if __name__ == "__main__":
    {"prepare": prepare, "texts": texts, "freeze": freeze, "gate": gate, "generate": generate, "report": report}[STAGE]()
