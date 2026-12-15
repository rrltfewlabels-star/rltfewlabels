"""Independent re-computation of the confirmation experiment p62, written without importing project code.

Reads the raw files (candidate scores of the re-ranker, the plan of the new questions, the prompt
lengths, the answers of the reader, the frozen thresholds) and recomputes with its own code what
p62_PREESPECIFICACION.md fixes and what out/p62_<re-ranker>.txt states:

  A  the new questions are the positions 1 000 onwards of the stated permutation and share no question
     with the 1 000 earlier ones;
  B  the distances to the top score stored in the plan equal those recomputed from the candidate file;
  C  the frozen margin and token budget are the values closest in mean prompt tokens to the fixed depth
     on the 1 000 earlier questions;
  D  the frozen file was committed before the first answer existed;
  E  answer F1, exact match, passages and tokens of every policy;
  F  the differences of the pre-specified tests, their bootstrap intervals (other random draws than the
     report, so a tolerance applies), a normal-approximation interval, and the Holm adjustment;
  G  the cost statement (tokens of margin(8) against fixed 8).

Each check prints one line, [PASS], [FAIL] or [SKIP] (input missing).  A PASS means that two
implementations agree, not that the design is right.

Usage: python -I verificar_p62.py > out/VERIFICACION_p62.txt
"""
import collections
import csv
import json
import re
import string
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; H = Path.home() / "replica_cohen"; CAP, BOOT = 30, 10000
POLICIES = ("fixed 8", "fixed 9", "fixed 10", "margin(8)", "prefix(8)", "margin(10)", "prefix(10)"); LINES = []


def say(ok, name, got, stated, tol, source):
    tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL"); LINES.append(tag)
    print(f"[{tag}] {name}: recomputed {got} | stated {stated} | tolerance {tol} | {source}", flush=True)


def close(name, got, stated, tol, source, fmt=".4f"):
    say(abs(got - stated) <= tol, name, format(got, fmt), format(stated, fmt), tol, source)


def words(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation); return [w for w in s.split() if w not in ("a", "an", "the")]


def answer_f1(pred, gold):
    p, g = words(pred), words(gold)
    if " ".join(p) in ("yes", "no", "noanswer") or " ".join(g) in ("yes", "no", "noanswer"):
        return float(p == g)
    c = sum((collections.Counter(p) & collections.Counter(g)).values()); return 0.0 if c == 0 else 2 * c / (len(p) + len(g))


def candidates(rr):
    """Per query, in file order: distances to the top score of the first CAP passages in re-ranker order (ties by BM25 rank), their ids, and whether any candidate is relevant."""
    rows = collections.OrderedDict()
    for r in csv.DictReader(open(H / "ood2" / f"out_{rr}" / "hotpotqa_s1_candidates.csv")):
        rows.setdefault(r["query_id"], []).append((-float(r["ce_deterministic"]), float(r["cand_rank_bm25"]), r["doc_name"], float(r["rel"]) >= 1))
    out = collections.OrderedDict()
    for q, L in rows.items():
        anyrel = any(x[3] for x in L); L = sorted(L, key=lambda x: (x[0], x[1]))[:CAP]; out[q] = (np.array([L[0][0] - x[0] for x in L]) * -1, [x[2] for x in L], anyrel)
    return out


def stated(rr):
    """Numbers printed by the report, or None when it does not exist yet."""
    p = OUT / f"p62_{rr}.txt"
    if not p.exists():
        return None
    t = p.read_text(); S = {"n": int(re.search(r": (\d+) of (\d+) new questions", t).group(1)), "table": {}, "diff": {}, "holm": {}}
    for m in re.finditer(r"^(fixed \d+|margin\(\d+\)|prefix\(\d+\))\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", t, re.M):
        S["table"][m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4, 5))
    for m in re.finditer(r"^  (exact match, )?(\S+(?: \d+)?) - (\S+(?: \d+)?): ([+-][\d.]+) \[([+-][\d.]+); ([+-][\d.]+)\], p=([\d.]+)(?:, Holm p=([\d.]+))?", t, re.M):
        key = (bool(m.group(1)), m.group(2), m.group(3)); S["diff"][key] = tuple(float(m.group(i)) for i in (4, 5, 6, 7))
        if m.group(8):
            S["holm"][key] = float(m.group(8))
    m = re.search(r"margin\(8\) are ([+-][\d.]+) % of those of fixed 8 \((within|outside)", t); S["cost"] = (float(m.group(1)), m.group(2)) if m else None
    m = re.search(r"effect of the re-ranker.*?(\d+) questions: ([+-][\d.]+) \[([+-][\d.]+); ([+-][\d.]+)\]", t); S["effect"] = (int(m.group(1)),) + tuple(float(m.group(i)) for i in (2, 3, 4)) if m else None
    return S


def cuts(dist, tok, fr):
    c = {"fixed 8": 8, "fixed 9": 9, "fixed 10": 10}
    for m in ("8", "10"):
        c[f"margin({m})"] = max(sum(1 for d in dist if d <= fr[m]["delta"]), 1); c[f"prefix({m})"] = max(sum(1 for x in tok if x <= fr[m]["budget"]), 1)
    return c


def scores(rr, fr):
    """Per policy, arrays over the first questions of the plan for which every needed answer exists: F1, exact match, passages, tokens."""
    w = H / "p62" / f"hotpotqa__{rr}"; P = json.load(open(w / "plan.json"))["queries"]; TK = json.load(open(w / "tokens_qwen7b.json")); A = {}
    for line in open(w / "answers_qwen7b.jsonl"):
        r = json.loads(line); A[(r["qid"], r["k"])] = r
    R = {p: [] for p in POLICIES}
    for q in P:
        if q["qid"] not in TK:
            break
        c = cuts(q["dist"], TK[q["qid"]], fr)
        if any((q["qid"], k) not in A for k in c.values()):
            break
        for p, k in c.items():
            a = A[(q["qid"], k)]; R[p].append((max(answer_f1(a["answer"], g) for g in q["gold"]), float(any(words(a["answer"]) == words(g) for g in q["gold"])), k, a["tokens"]))
    return {p: np.array(x, float).reshape(-1, 4) for p, x in R.items()}, len(P)


def boot(d, seed):
    rs = np.random.default_rng(seed); n = len(d); m = np.array([d[rs.integers(0, n, n)].mean() for _ in range(BOOT)])
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), max(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())), 1 / BOOT)


def main():
    frozen = json.load(open(HERE / "p62_frozen.json")); R = {}
    for rr in ("bgem3", "minilm6"):
        fr = frozen[f"{rr}/qwen7b"]; w = H / "p62" / f"hotpotqa__{rr}"; G = candidates(rr); P = json.load(open(w / "plan.json"))["queries"]; old = json.load(open(H / "ragv" / f"hotpotqa__{rr}" / "plan.json"))["queries"]
        # A: the question set
        qid = [q for q, g in G.items() if g[2]]; perm = np.random.RandomState(0).permutation(len(qid))
        say([qid[i] for i in perm[1000:]] == [q["qid"] for q in P], f"A {rr}: new questions are positions 1 000 onwards of the permutation, in order", len(P), len(qid) - 1000, 0, "candidates csv, p62 plan.json")
        say([qid[i] for i in perm[:1000]] == [q["qid"] for q in old] and not {q["qid"] for q in P} & {q["qid"] for q in old}, f"A {rr}: the 1 000 earlier questions are the first of the permutation and none is among the new ones", len({q["qid"] for q in P} & {q["qid"] for q in old}), 0, 0, "ragv plan.json")
        # B: distances and passages of the plan
        bad = sum(1 for q in P if q["docs"] != G[q["qid"]][1] or np.abs(np.array(q["dist"]) - G[q["qid"]][0]).max() > 1e-6)
        say(bad == 0, f"B {rr}: passages and distances to the top score of the plan equal those of the candidate file (questions that differ)", bad, 0, 0, "candidates csv")
        # C: the frozen thresholds, from the 1 000 earlier questions
        T = {}
        for line in open(H / "ragv" / f"hotpotqa__{rr}" / "answers_qwen7b.jsonl"):
            r = json.loads(line); T[(r["qid"], r["k"])] = r["tokens"]
        D = np.stack([G[q["qid"]][0] for q in old]); TK = np.array([[T[(q["qid"], k)] for k in range(1, CAP + 1)] for q in old], float)
        for m in ("8", "10"):
            target = TK[:, int(m) - 1].mean(); close(f"C {rr}, m={m}: mean prompt tokens of the fixed depth on the earlier questions", target, fr[m]["target tokens"], 0.001, "p62_frozen.json", ".3f")
            for name, X in (("delta", D), ("budget", TK)):
                best = None
                for c in np.unique(X):
                    k = np.maximum((X <= c).sum(1), 1); mean = TK[np.arange(len(TK)), k - 1].mean()
                    if best is None or abs(mean - target) < best[0]:
                        best = (abs(mean - target), float(c), mean)
                close(f"C {rr}, m={m}: frozen {name} (value whose mean tokens are closest to the fixed depth)", best[1], fr[m][name], 1e-6, "p62_frozen.json", ".6f")
        # E to G: the report
        S = stated(rr); af = w / "answers_qwen7b.jsonl"
        if S is None or not af.exists():
            say(None, f"E-G {rr}: report", "-", "-", "-", f"out/p62_{rr}.txt or the answers are missing"); continue
        R[rr], total = scores(rr, fr); n = len(R[rr]["fixed 8"]); say(n == S["n"], f"E {rr}: questions with every answer needed", n, S["n"], 0, f"p62_{rr}.txt")
        for p in POLICIES:
            for j, (what, tol) in enumerate((("answer F1", 0.00006), ("exact match", 0.00006), ("mean passages", 0.006), ("mean prompt tokens", 0.6))):
                close(f"E {rr}, {p}: {what}", R[rr][p][:, j].mean(), S["table"][p][j], tol, f"p62_{rr}.txt")
        ps = {}
        for (exact, a, b), (o, lo, hi, pv) in S["diff"].items():
            d = R[rr][a][:, int(exact)] - R[rr][b][:, int(exact)]; go, glo, ghi, gp = boot(d, 62); se = d.std(ddof=1) / np.sqrt(n); tag = f"F {rr}, {'exact match, ' if exact else ''}{a} - {b}"; ps[(exact, a, b)] = gp
            close(f"{tag}: mean difference", go, o, 0.00006, f"p62_{rr}.txt"); close(f"{tag}: lower end of the bootstrap interval (own draws)", glo, lo, 0.0015, f"p62_{rr}.txt"); close(f"{tag}: upper end of the bootstrap interval (own draws)", ghi, hi, 0.0015, f"p62_{rr}.txt")
            close(f"{tag}: lower end by the normal approximation, mean - 1.96 standard errors", go - 1.96 * se, lo, 0.002, f"p62_{rr}.txt"); close(f"{tag}: upper end by the normal approximation", go + 1.96 * se, hi, 0.002, f"p62_{rr}.txt")
            say((gp < 0.05) == (pv < 0.05) and abs(gp - pv) <= max(0.01, 0.25 * pv), f"{tag}: bootstrap p (own draws; same side of 0.05)", f"{gp:.4f}", f"{pv:.4f}", "0.01 or 25 %", f"p62_{rr}.txt")
        if S["holm"]:
            keys = sorted(S["holm"], key=lambda k: S["diff"][k][3]); raw = [S["diff"][k][3] for k in keys]; adj = [min(1.0, 2 * raw[0])]; adj.append(max(adj[0], raw[1]))
            for k, a in zip(keys, adj):
                close(f"F {rr}, {k[1]} - {k[2]}: Holm p over the two primary tests, from the stated p-values", a, S["holm"][k], 0.00006, f"p62_{rr}.txt")
        if S["cost"]:
            ratio = R[rr]["margin(8)"][:, 3].mean() / R[rr]["fixed 8"][:, 3].mean(); close(f"G {rr}: prompt tokens of margin(8) relative to fixed 8, percent", 100 * (ratio - 1), S["cost"][0], 0.06, f"p62_{rr}.txt", ".2f")
            say(("within" if abs(ratio - 1) <= 0.03 else "outside") == S["cost"][1], f"G {rr}: inside the 3 percent band", "within" if abs(ratio - 1) <= 0.03 else "outside", S["cost"][1], 0, f"p62_{rr}.txt")
    # the effect of the re-ranker, paired by question
    for rr, other in (("bgem3", "minilm6"), ("minilm6", "bgem3")):
        S = stated(rr)
        if S is None or not S["effect"] or other not in R or rr not in R:
            say(None, f"F {rr}: effect of the re-ranker", "-", "-", "-", "a report or the answers of one re-ranker are missing"); continue
        m = min(len(R[rr]["fixed 8"]), len(R[other]["fixed 8"])); d = (R[rr]["margin(8)"][:m, 0] - R[rr]["fixed 8"][:m, 0]) - (R[other]["margin(8)"][:m, 0] - R[other]["fixed 8"][:m, 0]); o, lo, hi, _ = boot(d, 63)
        say(m == S["effect"][0], f"F {rr}: questions in the effect of the re-ranker", m, S["effect"][0], 0, f"p62_{rr}.txt"); close(f"F {rr}: (margin(8) - fixed 8) minus the same with {other}", o, S["effect"][1], 0.00006, f"p62_{rr}.txt")
        close(f"F {rr}: effect of the re-ranker, lower end (own draws)", lo, S["effect"][2], 0.0015, f"p62_{rr}.txt"); close(f"F {rr}: effect of the re-ranker, upper end (own draws)", hi, S["effect"][3], 0.0015, f"p62_{rr}.txt")
    # D: the frozen file and the plan were committed before any answer existed
    log = H / "vast_watch" / "log62.txt"
    try:
        commit = subprocess.run(["git", "-C", str(HERE), "log", "-1", "--format=%cd", "--date=format-local:%d %H:%M", "--", "p62_frozen.json", "p62_PREESPECIFICACION.md"], capture_output=True, text=True).stdout.strip()
        changed = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "p62_frozen.json", "p62_PREESPECIFICACION.md"], capture_output=True, text=True).stdout.strip()
        empty = [line[:8] for line in open(log) if "remote: 0 0 |" in line]
        say(bool(commit) and bool(empty) and commit < empty[-1] and not changed, "D: last commit of p62_frozen.json and of the pre-specification (day hour) precedes a watcher line that still counts zero answers on the rented machine, and neither file changed since", commit, empty[-1] if empty else "-", 0, "git log, vast_watch/log62.txt")
    except OSError:
        say(None, "D: commit before the first answer", "-", "-", "-", "git or the watcher log is missing")
    print(f"\n{LINES.count('PASS')} PASS, {LINES.count('FAIL')} FAIL, {LINES.count('SKIP')} SKIP")


if __name__ == "__main__":
    main()
