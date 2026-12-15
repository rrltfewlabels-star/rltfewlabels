"""A language model as judge of the stored answers (implements p70_PREESPECIFICACION.md).

Stages:
  judge   grades every distinct (question, answer) pair of the stored answers of the two Qwen readers; resumable;
          writes ~/replica_cohen/judge/judgments_phi4.jsonl
  sheet   writes the two files for the validation by an author (no reader, policy, score or judgment in them)

Usage: python p70_llm_judge.py judge|sheet
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

H = Path.home() / "replica_cohen"; OUT = H / "judge"; JUDGE = "microsoft/phi-4"; READERS = ("qwen7b", "qwen14b")
SOURCES = [("hotpotqa-new", "p62/hotpotqa__bgem3"), ("hotpotqa", "ragv/hotpotqa__bgem3"), ("nq", "ragv/nq__bgem3"), ("hotpotqa", "ragv/hotpotqa__minilm6"), ("nq", "ragv/nq__minilm6"), ("hotpotqa-new", "p62/hotpotqa__minilm6")]
SYSTEM = "You grade short answers to questions. Reply with one word, correct or incorrect."
RULE = "The candidate is correct if it gives the same answer as one of the references, even with other words or more or less detail. It is incorrect if it gives another answer, no answer, or says that the answer is not known.\nIs the candidate correct or incorrect?"


def user(question, gold, answer):
    return f"Question: {question}\nReference answers: {' | '.join(gold)}\nCandidate answer: {answer[:300]}\n\n{RULE}"


def items():
    """Distinct (set of questions, question id, answer) triples in the order of the pre-specification, with question and references."""
    seen, out = set(), []
    for name, path in SOURCES:
        Q = {q["qid"]: q for q in json.load(open(H / path / "plan.json"))["queries"]}
        for r in READERS:
            for x in map(json.loads, open(H / path / f"answers_{r}.jsonl")):
                key = (name, x["qid"], x["answer"])
                if key not in seen:
                    seen.add(key); out.append((key, Q[x["qid"]]["question"], Q[x["qid"]]["gold"]))
    return out


def judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT.mkdir(exist_ok=True); log = OUT / "judgments_phi4.jsonl"; done = {(r["set"], r["qid"], r["answer"]) for r in map(json.loads, open(log))} if log.exists() else set()
    todo = [x for x in items() if x[0] not in done]; print(len(todo), "pairs to judge,", len(done), "done", flush=True)
    if not todo:
        return print("JUDGE_DONE", flush=True)
    tok = AutoTokenizer.from_pretrained(JUDGE); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.float16).cuda().eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    with open(log, "a") as f:
        for b in range(0, len(todo), 32):
            batch = todo[b:b + 32]; text = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(q, g, k[2])}], tokenize=False, add_generation_prompt=True) for k, q, g in batch]
            enc = tok(text, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
            for (k, q, g), o in zip(batch, gen):
                f.write(json.dumps({"set": k[0], "qid": k[1], "answer": k[2], "reply": tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if b % 3200 == 0:
                print(b, "of", len(todo), flush=True)
    print("JUDGE_DONE", flush=True)


def sheet():
    """The 200 random triples of Part 1 (fixed 8 and margin(8), bge-reranker-v2-m3, both readers) and, when judgments exist, 100 among the disagreements with exact match."""
    import p34_rag_answers as base
    path = H / "p62" / "hotpotqa__bgem3"; P = json.load(open(path / "plan.json"))["queries"]; fr = json.load(open(Path(__file__).resolve().parent / "p62_frozen.json"))["bgem3/qwen7b"]; TK = json.load(open(path / "tokens_qwen7b.json")); pool = {}
    for r in READERS:
        A = {(x["qid"], x["k"]): x["answer"] for x in map(json.loads, open(path / f"answers_{r}.jsonl"))}
        for q in P:
            for k in (8, max(int((np.asarray(q["dist"]) <= fr["8"]["delta"]).sum()), 1)):
                pool[(q["qid"], A[(q["qid"], k)])] = q
    keys = sorted(pool); rs = np.random.RandomState(0); pick = [keys[i] for i in rs.permutation(len(keys))[:200]]; OUT.mkdir(exist_ok=True)

    def write(name, rows):
        with open(OUT / name, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "question", "reference answers", "candidate answer", "label (correct / incorrect)"])
            for i, (qid, a) in enumerate(rows):
                w.writerow([i + 1, pool[(qid, a)]["question"], " | ".join(pool[(qid, a)]["gold"]), a, ""])
        json.dump([{"id": i + 1, "qid": qid, "answer": a} for i, (qid, a) in enumerate(rows)], open(OUT / name.replace(".csv", "_key.json"), "w"))
    write("validation_random_200.csv", pick); print(f"{len(keys)} distinct pairs in the pool; validation_random_200.csv written")
    log = OUT / "judgments_phi4.jsonl"
    if log.exists():
        J = {(r["qid"], r["answer"]): r["reply"].lower().startswith("correct") for r in map(json.loads, open(log)) if r["set"] == "hotpotqa-new"}
        dis = [k for k in keys if k in J and k not in set(pick) and J[k] != any(base.norm(k[1]) == base.norm(g) for g in pool[k]["gold"])]
        write("validation_disagreements_100.csv", [dis[i] for i in np.random.RandomState(1).permutation(len(dis))[:100]]); print(f"{len(dis)} pairs where the judge and exact match disagree; validation_disagreements_100.csv written")


if __name__ == "__main__":
    {"judge": judge, "sheet": sheet}[sys.argv[1]]()
