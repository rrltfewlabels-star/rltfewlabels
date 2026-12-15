"""Load the original training script with one optional addition: intermediate checkpoints.

The original file ``run_n16_cohen_head.py`` is never edited. When the environment variable
SAVE_EVERY is a positive number N, its source is read, two insertions are made in memory (one
constant and one block that saves the model weights every N steps), and the result is executed as
the module ``run_n16_cohen_head``. Saving weights does not use the random number generator and does
not touch the optimiser, so the trained model is the same with and without it; ``gate_logged_training.py``
checks this by comparing the final weights of both variants.
"""
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANCHOR_CONST = "WORKERS = int(os.environ.get('WORKERS', 6))\n"
ANCHOR_LOOP = "        acc['loss'] += loss.detach(); acc['rank'] += rank_loss.detach(); acc['n'] += 1\n"
INSERT_CONST = "SAVE_EVERY = int(os.environ.get('SAVE_EVERY', 0))\n"
INSERT_LOOP = (
    "        if SAVE_EVERY and (step + 1) % SAVE_EVERY == 0 and not args.pilot:\n"
    "            _inter = CKPT / 'intermediate'; _inter.mkdir(exist_ok=True)\n"
    "            torch.save({_k: _v.detach().cpu().clone() for _k, _v in model.state_dict().items()},\n"
    "                       _inter / f'{tag}-step{step + 1:06d}.pt')\n")


def load():
    """Return the training module, patched in memory when SAVE_EVERY > 0."""
    path = HERE / "run_n16_cohen_head.py"
    src = path.read_text()
    patched = int(os.environ.get("SAVE_EVERY", "0")) > 0
    if patched:
        assert src.count(ANCHOR_CONST) == 1 and src.count(ANCHOR_LOOP) == 1, "the original script changed; anchors not found"
        src = src.replace(ANCHOR_CONST, ANCHOR_CONST + INSERT_CONST).replace(ANCHOR_LOOP, INSERT_LOOP + ANCHOR_LOOP)
    deterministic = os.environ.get("DETERMINISTIC", "0") == "1"
    if deterministic:                      # must be set before CUDA is initialised
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    mod = types.ModuleType("run_n16_cohen_head"); mod.__file__ = str(path)
    sys.modules["run_n16_cohen_head"] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    mod.LOGGED_TRAINING = patched
    mod.DETERMINISTIC = deterministic
    if deterministic:                      # experimental control, not used for the replication itself
        mod.torch.use_deterministic_algorithms(True)
        mod.torch.backends.cudnn.benchmark = False
        if os.environ.get("NO_AMP", "0") == "1":
            mod.AMP = False
    return mod
