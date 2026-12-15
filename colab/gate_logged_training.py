"""Equivalence gate: training with intermediate checkpoints gives the same weights as training without.

Trains BERT-L2 D and B for a few hundred steps with SAVE_EVERY set and compares every tensor of the
final checkpoints with those of a reference run made by the unmodified script (same machine, same
seed, same steps). Usage: REF_CKPT=<dir of the reference run> CKPT=<new dir> STEPS=300 SAVE_EVERY=100 python gate_logged_training.py
"""
import os
import sys
from pathlib import Path

sys.argv = [sys.argv[0]] + (["--repo", os.environ["REPO_DIR"]] if os.environ.get("REPO_DIR") else [])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logged_training  # noqa: E402

R = logged_training.load()
torch = R.torch
ref = Path(os.environ["REF_CKPT"]); table = R.triples_table(); ok = True
print("patched:", R.LOGGED_TRAINING, "| SAVE_EVERY", os.environ.get("SAVE_EVERY"), "| steps", R.STEPS)
for kind in ("D", "B"):
    tag = f"bert-l2-{kind}-s1"
    for f in (R.CKPT / f"{tag}.pt", R.TRN / f"{tag}.json"):      # force a fresh training, never a resume
        if f.exists():
            f.unlink()
    R.train("l2", kind, 1, table)
    new, old = torch.load(R.CKPT / f"{tag}.pt", map_location="cpu"), torch.load(ref / f"{tag}.pt", map_location="cpu")
    diff = max(float((new[k].double() - old[k].double()).abs().max()) for k in old)
    same = set(new) == set(old) and diff == 0.0
    ok &= same
    inter = sorted(p.name for p in (R.CKPT / "intermediate").glob(f"{tag}-step*.pt"))
    print(f"{tag}: tensors {len(old)} | max |difference| in final weights {diff:.3e} | {'IDENTICAL' if same else 'DIFFERENT'} | intermediate: {inter}")
print("GATE", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
