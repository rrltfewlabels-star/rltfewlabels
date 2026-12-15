"""Diagnostic for p64 (exploratory, written after the first report): does batching with left padding change the answers?

The generation of p49 batches eight prompts when they hold at most five passages.  The 14B reader answers "yes" or
"no" far more often than the 7B reader at small depths.  This script regenerates, one prompt at a time and without
padding, the answers of the first 200 evaluation queries of HotpotQA with bge-reranker-v2-m3 at depths 1 and 2, and
compares them with the stored answers (generated in batches of eight).

Usage: P64_READER=7b|14b python p64_diag_padding.py
"""
import json
import os
import sys

READER = {"7b": "Qwen/Qwen2.5-7B-Instruct", "14b": "Qwen/Qwen2.5-14B-Instruct"}[os.environ.get("P64_READER", "14b")]; TAG = "qwen" + os.environ.get("P64_READER", "14b")
os.environ["READER"] = "Qwen/Qwen2.5-7B-Instruct"; sys.argv = [sys.argv[0], "report", "hotpotqa", "bgem3"]
import p34_rag_answers as base  # noqa: E402
import p49_rag_variants as v  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

P = json.load(open(v.W / "plan.json")); T = json.load(open(v.W / "texts.json")); A = {(r["qid"], r["k"]): r["answer"] for r in map(json.loads, open(v.W / f"answers_{TAG}.jsonl"))}
tok = AutoTokenizer.from_pretrained(READER); model = AutoModelForCausalLM.from_pretrained(READER, dtype=torch.float16).cuda().eval(); yn = lambda a: a.strip().lower().rstrip(".") in ("yes", "no")
for k in (1, 2):
    same = new_yn = old_yn = 0; Q = P["queries"][:200]
    for q in Q:
        text = tok.apply_chat_template([{"role": "system", "content": base.SYSTEM}, {"role": "user", "content": v.build(q, k, T)}], tokenize=False, add_generation_prompt=True); enc = tok([text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        a = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip(); same += a == A[(q["qid"], k)]; new_yn += yn(a); old_yn += yn(A[(q["qid"], k)])
    print(f"{TAG}, {k} passage(s), {len(Q)} queries: answers without padding equal to the stored ones in {same}; yes/no answers {new_yn} without padding, {old_yn} stored", flush=True)
