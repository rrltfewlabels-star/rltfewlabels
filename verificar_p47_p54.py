"""Independent re-computation of rows of the experiments p47 to p54, written without importing project code.

Reads the raw files (candidate scores and labels, plans, answers of the readers) and recomputes, with
its own implementation of the measures, the fitting and the cross-fitting, a set of numbers that the
output files in out/ state.  Each check prints one line, [PASS] or [FAIL], with the recomputed value,
the stated value and the tolerance; checks whose input files are missing print [SKIP].  A PASS means
that two implementations agree, not that the experimental design is right.

Usage: python verificar_p47_p54.py > out/VERIFICACION_p47_p54.txt
"""
import collections
import csv
import json
import re
import string
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; H = Path.home() / "replica_cohen"; CAP, DRAWS, NL = 30, 200, 10
LINES = []


def say(ok, name, got, stated, tol, source):
    tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL"); LINES.append(tag)
    print(f"[{tag}] {name}: recomputed {got} | stated {stated} | tolerance {tol} | {source}", flush=True)


def close(name, got, stated, tol, source):
    say(abs(got - stated) <= tol, name, f"{got:.4f}", f"{stated:.4f}", tol, source)


def words(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation); return [w for w in s.split() if w not in ("a", "an", "the")]


def answer_f1(pred, gold):
    p, g = words(pred), words(gold)
    if " ".join(p) in ("yes", "no", "noanswer") or " ".join(g) in ("yes", "no", "noanswer"):
        return float(p == g)
    c = sum((collections.Counter(p) & collections.Counter(g)).values()); return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def lists(path, keep=None):
    """Per query: distances to the top score and relevance, in re-ranker order (ties by BM25 rank)."""
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        if keep is None or r["query_id"] in keep:
            rows[r["query_id"]].append((-float(r["ce_deterministic"]), float(r["cand_rank_bm25"]), int(float(r["rel"]) >= 1), r["doc_name"]))
    out = {}
    for q, L in rows.items():
        L.sort(key=lambda x: (x[0], x[1])); s = np.array([-x[0] for x in L]); out[q] = (s[0] - s, np.array([x[2] for x in L]), [x[3] for x in L])
    return out


def fbeta(y, beta):
    a = np.cumsum(y, 1); k = np.arange(1, y.shape[1] + 1); return (1 + beta * beta) * a / (k + beta * beta * y.sum(1, keepdims=True))


def counts(D, t, cap=None):
    c = np.maximum((D <= t).sum(1), 1); return np.minimum(c, cap) if cap else c


def best_margin(D, G, cap=None, pool=None):
    """Smallest margin with the highest mean of G at the cut it produces (G indexed by cut - 1, or by cut when cap is given)."""
    cand = np.unique(D if pool is None else D[:, :pool]); k = np.stack([np.searchsorted(d, cand, side="right") for d in D]); k = np.maximum(k, 1)
    if cap:
        k = np.minimum(k, cap); score = np.take_along_axis(G, k, 1).mean(0)
    else:
        score = np.take_along_axis(G, k - 1, 1).mean(0)
    return cand[int(np.argmax(np.round(score, 12)))]


def stated(path, name, col=0):
    m = re.search(rf"^{re.escape(name)}\s+(.*)$", Path(path).read_text().split("20 labelled queries")[0], re.M); return float(m.group(1).split()[col])


def load(data, rr, reader):
    W = H / "ragv" / f"{data}__{rr}"; f = W / f"answers_{reader}.jsonl"
    if not f.exists():
        return None
    plan = json.load(open(W / "plan.json"))["queries"]; ans = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(f))}
    if len(ans) < (CAP + 1) * len(plan):
        return None
    root = "ood2"; L = lists(H / root / ("out_minilm6" if rr == "minilm6" else "out_bgem3") / f"{data}_s1_candidates.csv", {q["qid"] for q in plan})
    D = np.stack([L[q["qid"]][0] for q in plan]); Y = np.stack([L[q["qid"]][1] for q in plan]).astype(float)
    AF = np.array([[max(answer_f1(ans[(q["qid"], k)], g) for g in q["gold"]) for k in range(CAP + 1)] for q in plan])
    TXT = [[" ".join(words(ans[(q["qid"], k)])) for k in range(CAP + 1)] for q in plan]; return plan, ans, D, Y, AF, TXT


def crossfit(D, Y, AF):
    """Mean answer F1 and mean passages of the rules, 200 draws of ten labelled queries, evaluated on the rest."""
    n = len(D); F1, F3 = fbeta(Y, 1), fbeta(Y, 3); S = collections.defaultdict(lambda: np.zeros(n)); K = collections.defaultdict(lambda: np.zeros(n)); cnt = np.zeros(n)
    for d in range(DRAWS):
        perm = np.random.RandomState(d).permutation(n); tr, te = perm[:NL], perm[NL:]; cnt[te] += 1; cuts = {}
        cuts["margin (passage)"] = counts(D, best_margin(D[tr], F1[tr]), CAP); cuts["margin (F3)"] = counts(D, best_margin(D[tr], F3[tr]), CAP)
        cuts["margin (answer)"] = counts(D, best_margin(D[tr], AF[tr], CAP, CAP), CAP)
        cuts["fixed (answer)"] = np.full(n, int(np.argmax(AF[tr, 1:].mean(0))) + 1); cuts["fixed (F3)"] = np.full(n, min(int(np.argmax(F3[tr].mean(0))) + 1, CAP))
        for r, c in cuts.items():
            S[r][te] += AF[te, c[te]]; K[r][te] += c[te]
    return {r: ((S[r] / cnt).mean(), (K[r] / cnt).mean()) for r in S}


def check_answers(data, rr, reader, f47, f50, f53):
    X = load(data, rr, reader); tag = f"{data}/{rr}/{reader}"
    if X is None or not Path(f47).exists():
        say(None, f"{tag}: answer experiments", "-", "-", "-", "answers or output file missing"); return
    plan, ans, D, Y, AF, TXT = X; R = crossfit(D, Y, AF)
    close(f"{tag}: answer F1 at k=10", AF[:, 10].mean(), stated(f47, "k=10"), 0.0001, Path(f47).name)
    for name in ("margin (passage)", "margin (answer)", "fixed (answer)"):
        close(f"{tag}: answer F1 of {name}", R[name][0], stated(f47, name), 0.001, Path(f47).name)
        close(f"{tag}: mean passages of {name}", R[name][1], stated(f47, name, 2), 0.05, Path(f47).name)
    if Path(f50).exists():
        for name in ("margin (F3)", "fixed (F3)"):
            close(f"{tag}: answer F1 of {name}", R[name][0], stated(f50, name), 0.001, Path(f50).name)
        close(f"{tag}: answer F1 of margin fitted on F1 (p50)", R["margin (passage)"][0], stated(f50, "margin (F1)"), 0.001, Path(f50).name)
    block = [b for b in Path(f53).read_text().split("\n\n") if b.startswith(f"{data}, ") and f"re-ranker {rr}" in b and (("Qwen" in b) == (reader == "qwen7b"))] if Path(f53).exists() else []
    if block:
        stop = []
        for t in TXT:
            k = next((i for i in range(2, 11) if t[i] == t[i - 1]), 10); stop.append(k)
        stop = np.array(stop); s2 = re.search(r"^S2\s+(\S+)\s+(\S+)", block[0], re.M)
        close(f"{tag}: answer F1 when stopping at the first repeated answer", AF[np.arange(len(stop)), stop].mean(), float(s2.group(1)), 0.0001, Path(f53).name)
        close(f"{tag}: mean stopping depth", stop.mean(), float(s2.group(2)), 0.01, Path(f53).name)
    f54 = OUT / "p54_answer_instability.txt"; block = [b for b in re.split(r"\n(?=\S)", f54.read_text()) if b.startswith(f"{data}, ") and f"re-ranker {rr}" in b and (("Qwen" in b) == (reader == "qwen7b"))] if f54.exists() else []
    if block:
        ok = AF[:, 1:] >= 0.5; back = np.mean([any(ok[j, a] and not ok[j, a + 1] and ok[j, a + 2:].any() for a in range(CAP - 2)) for j in range(len(ok))])
        close(f"{tag}: share of questions correct, then wrong, then correct again", back, float(re.search(r"correct again at some point: (\S+)", block[0]).group(1)), 0.001, f54.name)


def check_generation():
    """Answers produced by two independent generation runs for identical prompts must be identical."""
    for data, old in (("hotpotqa", H / "rag7b" / "answers.jsonl"), ("nq", H / "rag_nq" / "answers.jsonl")):
        new = H / "ragv" / f"{data}__bgem3" / "answers_qwen7b.jsonl"
        if not (old.exists() and new.exists()):
            say(None, f"{data}: two generation runs", "-", "-", "-", "files missing"); continue
        O = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(old))}; B = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(new))}
        pm = {q["qid"]: q["docs"] for q in json.load(open(H / "ragv" / f"{data}__minilm6" / "plan.json"))["queries"]}; pb = {q["qid"]: q["docs"] for q in json.load(open(H / "ragv" / f"{data}__bgem3" / "plan.json"))["queries"]}
        same = [(O[x] == B[x]) for x in O if x[1] >= 1 and x[0] in pb and pm[x[0]][:x[1]] == pb[x[0]][:x[1]]]
        say(sum(same) == len(same) and len(same) > 100, f"{data}: answers of two generation runs for identical prompts with passages", f"{sum(same)} of {len(same)} equal", "all equal", 0, "rag*/answers.jsonl against ragv/*__bgem3/answers_qwen7b.jsonl")
        smoke = H / "ragv" / f"{data}__minilm6" / "smoke_qwen7b.jsonl"; full = H / "ragv" / f"{data}__minilm6" / "answers_qwen7b.jsonl"
        if smoke.exists() and full.exists():
            A = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(full))}; Sm = [(r["qid"], r["k"], r["answer"]) for r in map(json.loads, open(smoke))]; eq = sum(A[(q, k)] == a for q, k, a in Sm)
            say(eq >= 0.99 * len(Sm), f"{data}: regenerated sample against the stored answers", f"{eq} of {len(Sm)} equal", "at least 99 percent equal", 0, "smoke_qwen7b.jsonl")
        else:
            say(None, f"{data}: regenerated sample against the stored answers", "-", "-", "-", "smoke_qwen7b.jsonl not generated yet")


def check_label_curve():
    """Fixed depth and margin columns of p51 for HotpotQA with ten labelled queries, five training sets."""
    f = OUT / "p51_choppy_label_curve.jsonl"
    if not f.exists():
        say(None, "p51 label curve", "-", "-", "-", "file missing"); return
    rows = collections.OrderedDict()
    for r in csv.DictReader(open(H / "ood2" / "out_minilm6" / "hotpotqa_s1_candidates.csv")):
        rows.setdefault(r["query_id"], []).append((-float(r["ce_deterministic"]), float(r["cand_rank_bm25"]), int(float(r["rel"]) >= 1)))
    D, Y = [], []
    for q, L in rows.items():
        if len(L) == 200 and sum(x[2] for x in L) > 0:
            L.sort(key=lambda x: (x[0], x[1])); s = np.array([-x[0] for x in L]); D.append(s[0] - s); Y.append([x[2] for x in L])
    D, Y = np.stack(D), np.array(Y, float); F = fbeta(Y, 1); perm = np.random.RandomState(0).permutation(len(D)); te, pool = perm[:1000], perm[1000:]
    S = {(r["n"], r["seed"]): r for r in map(json.loads, open(f)) if r["collection"] == "hotpotqa"}
    for seed in range(5):
        tr = pool[np.random.RandomState(seed).permutation(len(pool))[:10]]; fixed = F[te, int(np.argmax(F[tr].mean(0)))].mean(); c = counts(D[te], best_margin(D[tr], F[tr])); margin = F[te, c - 1].mean()
        close(f"p51 hotpotqa, n=10, seed {seed}: F1 of the fixed depth on the test queries", fixed, S[(10, seed)]["fixed"], 0.0005, f.name)
        close(f"p51 hotpotqa, n=10, seed {seed}: F1 of the margin rule on the test queries", margin, S[(10, seed)]["margin"], 0.0005, f.name)


if __name__ == "__main__":
    check_generation()
    for data in ("hotpotqa", "nq"):
        check_answers(data, "minilm6", "qwen7b", OUT / f"p47_{data}.txt", OUT / f"p50_{data}_minilm6_qwen7b.txt", OUT / "p53_answer_stability.txt")
        check_answers(data, "bgem3", "qwen7b", OUT / f"p49_{data}_bgem3_qwen7b.txt", OUT / f"p50_{data}_bgem3_qwen7b.txt", OUT / "p53_answer_stability.txt")
        check_answers(data, "minilm6", "phi35", OUT / f"p49_{data}_minilm6_phi35.txt", OUT / f"p50_{data}_minilm6_phi35.txt", OUT / "p53_answer_stability.txt")
        check_answers(data, "bgem3", "phi35", OUT / f"p49_{data}_bgem3_phi35.txt", OUT / f"p50_{data}_bgem3_phi35.txt", OUT / "p53_answer_stability.txt")
    check_label_curve()
    print(f"\n{LINES.count('PASS')} PASS, {LINES.count('FAIL')} FAIL, {LINES.count('SKIP')} SKIP")
