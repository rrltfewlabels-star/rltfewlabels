"""Cut-off rules fitted on answer quality instead of passage F1 (implements p47_PREESPECIFICACION.md).

The earlier answer experiments (p34, p36, p40) fitted every rule on passage F1 with ten labelled
queries.  Here the same ten queries are used to choose the parameter that maximises the F1 of the
answer of the reader, which needs an answer for every query and every number of passages.

Stages (the collection is the second argument, hotpotqa or nq):

  generate  (torch)  answers for every (query, number of passages 0..30) not generated yet; resumable.
                     Written to answers_allk.jsonl; the answers.jsonl of p36 and p40 is read, not modified.
  report    (pandas) 200 draws of ten labelled queries inside the 1 000 evaluation queries; fixed depth,
                     margin and range fitted on passage F1 and on answer F1; tests of the pre-specification.

The reader is set with the environment variable READER, the HotpotQA directory with RAG_DIR.

Usage: python p47_answer_fitted_rules.py generate|report hotpotqa|nq
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

STAGE, DATA = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]
if DATA == "nq":
    os.environ["RAG_DIR"] = "rag_nq"
import p34_rag_answers as base  # noqa: E402

H, W, N, CAP, BOOT, DRAWS = base.H, base.W, base.N, base.CAP, base.BOOT, 200
PLAN = W / ("plan_nq.json" if DATA == "nq" else "plan.json"); TEXTS = W / ("texts_nq.json" if DATA == "nq" else "texts.json")
CAND = H / "ood2" / "out_minilm6" / f"{DATA}_s1_candidates.csv"


def answers():
    A = {}
    for name in ("answers.jsonl", "answers_allk.jsonl"):
        if (W / name).exists():
            A.update({(r["qid"], r["k"]): r for r in map(json.loads, open(W / name))})
    return A


def build(q, k, T):
    """Prompt of p34 (HotpotQA, with titles) or of p40 (Natural Questions, without)."""
    if DATA == "nq":
        return base.prompt(q["question"], [{"title": "", "text": T[d]} for d in q["docs"][:k]]).replace("] : ", "] ")
    return base.prompt(q["question"], [T[d] for d in q["docs"][:k]])


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(PLAN)); T = json.load(open(TEXTS)); Q = {q["qid"]: q for q in P["queries"]}; done = set(answers())
    jobs = sorted({(q["qid"], k) for q in P["queries"] for k in range(CAP + 1)} - done, key=lambda x: x[1]); limit = int(os.environ.get("LIMIT", "0"))
    jobs = jobs[::max(1, len(jobs) // limit)][:limit] if limit else jobs; print(len(jobs), "generations to do,", len(done), "done", flush=True)
    tok = AutoTokenizer.from_pretrained(base.READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(base.READER, dtype=torch.float16).cuda().eval(); b = 0
    with open(W / ("answers_smoke.jsonl" if limit else "answers_allk.jsonl"), "a") as f:
        while b < len(jobs):
            size = 8 if jobs[b][1] <= 5 else (4 if jobs[b][1] <= 10 else (2 if jobs[b][1] <= 20 else 1)); batch = jobs[b:b + size]; b += size
            text = [tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": build(Q[q], k, T)}], tokenize=False, add_generation_prompt=True) for q, k in batch]
            enc = tok(text, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, m in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(m.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 500 < size:
                print(b, "of", len(jobs), "passages", batch[0][1], flush=True)
    print("GENERATION_DONE", DATA, flush=True)


def cut(V, t):
    """Number of passages a threshold delivers, at least one and at most the cap."""
    return np.minimum(np.maximum((V >= t).sum(1), 1), CAP)


def report():
    import pandas as pd
    P = json.load(open(PLAN)); A = answers(); nq = len(P["queries"]); cand = pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}); G = {q: g for q, g in cand.groupby("query_id", sort=False)}
    if DATA == "nq":
        gold = [q["gold"] for q in P["queries"]]
    else:
        g = pd.read_parquet(next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
        gold = [[g[q["orig"]]] for q in P["queries"]]
    S, C = [], []
    for q in P["queries"]:
        g = G[q["qid"]]; det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); y = (g["rel"].to_numpy()[o] >= 1).astype(float)
        assert list(g["doc_name"].to_numpy()[o][:CAP]) == q["docs"]; S.append(det[o]); C.append(2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum()))
    S, C = np.stack(S), np.stack(C); AF, EM, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for k in range(CAP + 1):
            a = A[(q["qid"], k)]; AF[j, k] = max(base.answer_f1(a["answer"], x) for x in gold[j]); EM[j, k] = any(base.norm(a["answer"]) == base.norm(x) for x in gold[j]); TK[j, k] = a["tokens"]
    V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; rows = np.arange(nq); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
    print(f"{DATA}, {nq} queries, reader {base.READER}, re-ranker MiniLM-L6, cuts capped at {CAP}; mean answer F1 by fixed number of passages:")
    print("  " + "  ".join(f"{k}:{AF[:, k].mean():.3f}" for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30)))

    def run(nl):
        K = {f"{r} ({o})": np.zeros(nq) for r in ("fixed", "margin", "range") for o in ("passage", "answer")}; M = {m: {r: np.zeros(nq) for r in K} for m in ("f1", "em", "k", "tokens")}; cnt = np.zeros(nq)
        for d in range(DRAWS):
            perm = np.random.RandomState(d).permutation(nq); tr, te = perm[:nl], perm[nl:]; cnt[te] += 1; cuts = {}
            cuts["fixed (passage)"] = np.full(nq, min(int(C[tr].mean(0).argmax()) + 1, CAP)); cuts["fixed (answer)"] = np.full(nq, int(AF[tr, 1:].mean(0).argmax()) + 1)
            for r in V:
                cuts[f"{r} (passage)"] = cut(V[r], base.fit(V[r][tr], C[tr]))
                T = np.unique(V[r][tr][:, :CAP])[::-1]; score = np.array([AF[tr, cut(V[r][tr], t)].mean() for t in T]); cuts[f"{r} (answer)"] = cut(V[r], T[score.argmax()])
            for r, c in cuts.items():
                M["f1"][r][te] += AF[te, c[te]]; M["em"][r][te] += EM[te, c[te]]; M["k"][r][te] += c[te]; M["tokens"][r][te] += TK[te, c[te]]
        for m in M:
            for r in M[m]:
                M[m][r] /= cnt
        best_p = np.minimum(C.argmax(1) + 1, CAP)
        for name, c in [(f"k={m}", np.full(nq, m)) for m in (5, 10, 20)] + [("best passage F1", best_p), ("best answer (bound)", AF[:, 1:].argmax(1) + 1)]:
            M["f1"][name], M["em"][name], M["k"][name], M["tokens"][name] = AF[rows, c], EM[rows, c], c.astype(float), TK[rows, c]
        return M

    def test(M, a, b):
        d = M["f1"][a] - M["f1"][b]; boot = d[idx].mean(1); return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1 / BOOT)
    for nl in (10, 20, 50):
        M = run(nl); print(f"\n{nl} labelled queries, {DRAWS} draws\n{'rule (fitted on)':22s} {'answer F1':>10s} {'exact':>7s} {'passages':>9s} {'tokens':>8s}")
        for r in sorted(M["f1"], key=lambda r: M["k"][r].mean()):
            print(f"{r:22s} {M['f1'][r].mean():10.4f} {M['em'][r].mean():7.4f} {M['k'][r].mean():9.2f} {M['tokens'][r].mean():8.0f}")
        primary = [("margin (answer)", "margin (passage)"), ("margin (answer)", "fixed (answer)"), ("range (answer)", "fixed (answer)"), ("margin (answer)", "k=10")]
        ps = [test(M, a, b) for a, b in primary]; order = np.argsort([p[3] for p in ps]); adj = [0.0] * 4; top = 0.0
        for rank, i in enumerate(order):
            top = max(top, min(1.0, (4 - rank) * ps[i][3])); adj[i] = top
        print(("primary tests" if nl == 10 else "same comparisons (descriptive)") + ", mean difference in answer F1 [95 % bootstrap interval], p, Holm-adjusted p over the four")
        for (a, b), (o, lo, hi, p), h in zip(primary, ps, adj):
            print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}, Holm p={h:.4f}")
        print("secondary")
        for a, b in [("fixed (answer)", "k=10"), ("range (answer)", "range (passage)"), ("range (answer)", "k=10"), ("fixed (answer)", "fixed (passage)"), ("best answer (bound)", "k=10"), ("best passage F1", "k=10")]:
            o, lo, hi, p = test(M, a, b); print(f"  {a} - {b}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}], p={p:.4f}")


if __name__ == "__main__":
    {"generate": generate, "report": report}[STAGE]()
