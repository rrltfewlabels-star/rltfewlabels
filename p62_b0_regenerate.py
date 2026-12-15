"""Integrity check of the answers of p62 written around a memory warning on the rented machine (3 Dec 2026).

While the generation for MiniLM-L6 was running, other processes were started by mistake on the same GPU, ran out
of memory and were stopped a few minutes later; the log of the generation has one allocation warning in that
interval, between its progress lines 3 000 and 4 000.  The answer file has no timestamps, so the interval is
bounded by position: this script regenerates the answers on lines LO + 1 to HI of the file (default 2 001 to
6 000, a window chosen wider than the incident on both sides, before any regenerated answer existed and without
looking at whether the stored answers are correct).

The original file is only read.  The batches are rebuilt from the order of the file with the batching rule of
p62_confirmation.py, so each regenerated answer comes from the same batch as the stored one.  Stages:

  sample    writes the list of (question, depth) pairs of the window, and counts duplicated pairs in the whole file
  generate  regenerates them into b0_regenerated_<reader>.jsonl
  compare   prompt tokens and answers, stored against regenerated; lists every difference

It does not touch the policies, the tests or the report of p62.

Usage: READER=... python p62_b0_regenerate.py sample|generate|compare minilm6
"""
import collections
import json
import os
import sys

STAGE = sys.argv[1]; LO, HI = int(os.environ.get("LO", "2000")), int(os.environ.get("HI", "6000"))
sys.argv = [sys.argv[0], "generate", sys.argv[2]]
import p62_confirmation as m  # noqa: E402

SAMPLE = m.W / f"b0_sample_{m.SHORT}.json"; OUT = m.W / f"b0_regenerated_{m.SHORT}.jsonl"


def stored():
    return [json.loads(line) for line in open(m.ANSWERS)]


def batches(rows):
    """Batches of the original run as (first line, pairs): the size depends on the depth of the first pair of each batch."""
    out, b = [], 0
    while b < len(rows):
        k = rows[b]["k"]; size = 8 if k <= 5 else (4 if k <= 10 else (2 if k <= 20 else 1)); out.append((b, [(r["qid"], r["k"]) for r in rows[b:b + size]])); b += size
    return out


def sample():
    rows = stored(); count = collections.Counter((r["qid"], r["k"]) for r in rows); B = [x for x in batches(rows) if LO <= x[0] < HI]
    json.dump({"lines": [B[0][0] + 1, B[-1][0] + len(B[-1][1])], "batches": B}, open(SAMPLE, "w"))
    print(f"sample {m.RR}/{m.SHORT}: {len(rows)} stored answers, {sum(c > 1 for c in count.values())} pairs stored more than once; window lines {B[0][0] + 1} to {B[-1][0] + len(B[-1][1])}: {len(B)} batches, {sum(len(p) for _, p in B)} pairs, depths {min(k for _, p in B for _, k in p)} to {max(k for _, p in B for _, k in p)}", flush=True)


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    B = json.load(open(SAMPLE))["batches"]; P = json.load(open(m.W / "plan.json")); T = json.load(open(m.W / "texts.json")); byq = {q["qid"]: q for q in P["queries"]}
    tok = AutoTokenizer.from_pretrained(m.v.READER); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(m.v.READER, dtype=torch.float16).cuda().eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    with open(OUT, "w") as f:
        for i, (_, batch) in enumerate(B):
            enc = tok([m.chat(tok, byq[q], k, T) for q, k in batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, k), g, a in zip(batch, gen, enc["attention_mask"]):
                f.write(json.dumps({"qid": q, "k": k, "tokens": int(a.sum()), "answer": tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()}) + "\n")
            f.flush()
            if i % 100 == 0:
                print("batch", i, "of", len(B), flush=True)
    print("REGENERATION_DONE", flush=True)


def compare():
    S = {(r["qid"], r["k"]): r for r in stored()}; R = [json.loads(line) for line in open(OUT)]; need = [tuple(p) for _, b in json.load(open(SAMPLE))["batches"] for p in b]
    got = {(r["qid"], r["k"]) for r in R}; tokens = sum(S[(r["qid"], r["k"])]["tokens"] == r["tokens"] for r in R); same = [S[(r["qid"], r["k"])]["answer"] == r["answer"] for r in R]
    print(f"compare {m.RR}/{m.SHORT}: {len(need)} pairs in the sample, {len(R)} regenerated, {len(set(need) - got)} missing, {len(R) - len(got)} repeated")
    print(f"  prompt tokens equal to the stored ones: {tokens} of {len(R)}"); print(f"  answers equal to the stored ones: {sum(same)} of {len(R)}")
    for r, ok in zip(R, same):
        if not ok:
            print(f"  DIFFERENT qid {r['qid']} depth {r['k']}: stored {S[(r['qid'], r['k'])]['answer']!r} | regenerated {r['answer']!r}")


if __name__ == "__main__":
    {"sample": sample, "generate": generate, "compare": compare}[STAGE]()
