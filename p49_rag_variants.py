"""Answer experiment of p47 for other re-rankers and readers (implements p49_PREESPECIFICACION.md).

A configuration is a collection (hotpotqa, nq), a re-ranker (minilm6, bgem3) and a reader (environment
variable READER).  Its files live in ~/replica_cohen/ragv/<collection>__<re-ranker>/:

  plan.json                the 1 000 evaluation queries of p34 / p40 with their reference answers and
                           the 30 best passages under this re-ranker
  texts.json               passage texts, in the format the prompt of that collection expects
  answers_<reader>.jsonl   one answer per query and number of passages 0..30

Stages:

  prepare   (pandas)    writes plan.json; for minilm6 the passages must equal those of the original plan
  texts     (pyserini for hotpotqa, plain files for nq) writes texts.json
  import47  copies the answers of p36 / p40 / p47 into the layout above (reference configuration)
  generate  (torch)     answers every missing (query, number of passages); resumable
  report    (pandas)    the analysis of p47, unchanged

Usage: python p49_rag_variants.py prepare|texts|import47|generate|report hotpotqa|nq minilm6|bgem3
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

STAGE, DATA, RR = sys.argv[1], sys.argv[2], sys.argv[3]; sys.argv = sys.argv[:1]
import p34_rag_answers as base  # noqa: E402

H, N, CAP, BOOT, DRAWS = base.H, base.N, base.CAP, base.BOOT, 200; W = H / "ragv" / f"{DATA}__{RR}"
SHORT = {"Qwen/Qwen2.5-7B-Instruct": "qwen7b", "microsoft/Phi-3.5-mini-instruct": "phi35"}; READER = os.environ.get("READER", "Qwen/Qwen2.5-7B-Instruct"); ANSWERS = W / f"answers_{SHORT[READER]}.jsonl"
CAND = H / "ood2" / f"out_{RR}" / f"{DATA}_s1_candidates.csv"
OLD = (H / "rag_nq", "plan_nq.json", "texts_nq.json") if DATA == "nq" else (next(p for p in (H / "rag7b", H / "rag") if (p / "plan.json").exists()), "plan.json", "texts.json")


def ranked(cand):
    """Per query: document ids, scores and relevance in the order of the re-ranker (ties by BM25 rank)."""
    out = {}
    for q, g in cand.groupby("query_id", sort=False):
        det = g["ce_deterministic"].to_numpy(float); o = np.lexsort((g["cand_rank_bm25"].to_numpy(float), -det)); out[q] = (g["doc_name"].to_numpy()[o], det[o], (g["rel"].to_numpy()[o] >= 1).astype(float))
    return out


def prepare():
    import pandas as pd
    P = json.load(open(OLD[0] / OLD[1])); G = ranked(pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}))
    if DATA == "nq":
        gold = [q["gold"] for q in P["queries"]]
    else:
        g = pd.read_parquet(next((Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub").glob("datasets--hotpotqa--hotpot_qa/snapshots/*/distractor/validation-*.parquet")), columns=["id", "answer"]).set_index("id")["answer"]
        gold = [[str(g[q["orig"]])] for q in P["queries"]]
    Q = [{"qid": q["qid"], "question": q["question"], "gold": a, "docs": list(G[q["qid"]][0][:CAP])} for q, a in zip(P["queries"], gold)]
    same = sum(q["docs"] == p["docs"] for q, p in zip(Q, P["queries"])); overlap = np.mean([len(set(q["docs"]) & set(p["docs"])) / CAP for q, p in zip(Q, P["queries"])])
    assert RR != "minilm6" or same == len(Q), "the passages of the reference re-ranker must equal the original plan"
    W.mkdir(parents=True, exist_ok=True); json.dump({"queries": Q}, open(W / "plan.json", "w"))
    print(f"{DATA} {RR}: {len(Q)} queries; identical top-{CAP} to the MiniLM-L6 plan in {same}; mean overlap of the top-{CAP} sets {overlap:.3f}; queries with a relevant passage in the top {CAP}: {sum(G[q['qid']][2][:CAP].sum() > 0 for q in Q)}")


def texts():
    P = json.load(open(W / "plan.json")); need = {d for q in P["queries"] for d in q["docs"]}; old = json.load(open(OLD[0] / OLD[2])); T = {d: old[d] for d in need if d in old}; missing = need - set(T)
    if missing and DATA == "nq":
        pairs = {(q["qid"], d) for q in P["queries"] for d in q["docs"] if d in missing}
        for line in open(H / "ood2" / "pools_text" / "nq" / "pool_top200.jsonl"):
            r = json.loads(line)
            if (r["query_id"], r["pid"]) in pairs:
                T[r["pid"]] = r["text"]
    elif missing:
        from pyserini.search.lucene import LuceneSearcher
        s = LuceneSearcher.from_prebuilt_index("beir-v1.0.0-hotpotqa.flat")
        for d in sorted(missing):
            raw = json.loads(s.doc(d).raw()); T[d] = {"title": raw.get("title", ""), "text": raw.get("text", raw.get("contents", ""))}
    assert need <= set(T); json.dump(T, open(W / "texts.json", "w")); print(f"{DATA} {RR}: {len(T)} passages, {len(need) - len(missing)} taken from the original texts, {len(missing)} read now")


def import47():
    assert RR == "minilm6" and SHORT[READER] == "qwen7b"; A = {}
    for name in ("answers.jsonl", "answers_allk.jsonl"):
        A.update({(r["qid"], r["k"]): r for r in map(json.loads, open(OLD[0] / name))})
    shutil.copy(OLD[0] / OLD[2], W / "texts.json")
    with open(ANSWERS, "w") as f:
        for key in sorted(A):
            f.write(json.dumps(A[key]) + "\n")
    print(f"{DATA}: {len(A)} answers imported")


def build(q, k, T):
    """Prompt of p34 (HotpotQA, with titles) or of p40 (Natural Questions, without)."""
    if DATA == "nq":
        return base.prompt(q["question"], [{"title": "", "text": T[d]} for d in q["docs"][:k]]).replace("] : ", "] ")
    return base.prompt(q["question"], [T[d] for d in q["docs"][:k]])


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    P = json.load(open(W / "plan.json")); T = json.load(open(W / "texts.json")); Q = {q["qid"]: q for q in P["queries"]}; limit = int(os.environ.get("LIMIT", "0")); out = W / f"smoke_{SHORT[READER]}.jsonl" if limit else ANSWERS
    done = {(r["qid"], r["k"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = sorted({(q["qid"], k) for q in P["queries"] for k in range(CAP + 1)} - done, key=lambda x: x[1]); jobs = jobs[::max(1, len(jobs) // limit)][:limit] if limit else jobs
    print(DATA, RR, READER, len(jobs), "generations to do,", len(done), "done", flush=True)
    if not jobs:
        print("GENERATION_DONE", DATA, RR, SHORT[READER], flush=True); return
    tok = AutoTokenizer.from_pretrained(READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(READER, dtype=torch.float16).cuda().eval(); b = 0
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    with open(out, "a") as f:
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
    print("GENERATION_DONE", DATA, RR, SHORT[READER], flush=True)


def cut(V, t):
    """Number of passages a threshold delivers, at least one and at most the cap."""
    return np.minimum(np.maximum((V >= t).sum(1), 1), CAP)


def report():
    import pandas as pd
    P = json.load(open(W / "plan.json")); A = {(r["qid"], r["k"]): r for r in map(json.loads, open(ANSWERS))}; nq = len(P["queries"]); G = ranked(pd.read_csv(CAND, dtype={"query_id": str, "doc_name": str}))
    gold = [q["gold"] for q in P["queries"]]; S, C = [], []
    for q in P["queries"]:
        docs, det, y = G[q["qid"]]; assert list(docs[:CAP]) == q["docs"]; S.append(det); C.append(2 * np.cumsum(y) / (np.arange(1, N + 1) + y.sum()))
    S, C = np.stack(S), np.stack(C); AF, EM, TK = np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1)), np.zeros((nq, CAP + 1))
    for j, q in enumerate(P["queries"]):
        for k in range(CAP + 1):
            a = A[(q["qid"], k)]; AF[j, k] = max(base.answer_f1(a["answer"], x) for x in gold[j]); EM[j, k] = any(base.norm(a["answer"]) == base.norm(x) for x in gold[j]); TK[j, k] = a["tokens"]
    V = {"margin": S - S[:, :1], "range": (S - S[:, :1]) / (S[:, :1] - S[:, -1:] + 1e-8)}; rows = np.arange(nq); idx = np.random.RandomState(0).randint(0, nq, (BOOT, nq))
    print(f"{DATA}, {nq} queries, reader {READER}, re-ranker {RR}, cuts capped at {CAP}; mean answer F1 by fixed number of passages:")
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
    {"prepare": prepare, "texts": texts, "import47": import47, "generate": generate, "report": report}[STAGE]()
