"""Build a self-contained run folder with a RUN_REPORT.md for one replication run.

One run is one execution of the replication on one machine. The folder is named
``<date>-<time>_<where>_<gpu>_replica-<models>-s1`` and holds the report, a machine-readable
manifest, the environment, every log, the training curves, the result folders (including the
Monte Carlo samples) and the checkpoints, so that nothing has to be copied by hand from a notebook.

Usage (from the repository root): python make_run_report.py --where colab --out /content/drive/MyDrive/replica_cohen
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--where", default="colab", help="short machine label used in the run name")
ap.add_argument("--out", required=True, help="root folder; the run goes to <out>/runs/<run_id>/")
ap.add_argument("--repo", default=".")
ap.add_argument("--ckpt", default=os.environ.get("CKPT", "/content/n16_ckpt"))
ap.add_argument("--extra-logs", nargs="*", default=[], help="additional log files or folders to copy")
ap.add_argument("--note", default="")
ap.add_argument("--code-version", default=os.environ.get("REPLICA_CODE_MD5", ""), help="md5 of the code package that ran")
A = ap.parse_args()
REPO = Path(A.repo).resolve(); TD = REPO / "results" / "ecir" / "trecdl19"; PUB = TD / "_published"; CK = Path(A.ckpt)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:
        return f"(failed: {e})"


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


tags = sorted(p.stem for p in CK.glob("*.pt")) if CK.exists() else []
keys = sorted({t.split("-")[1] for t in tags})
gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader | head -1").replace("NVIDIA ", "").replace(" ", "-") or "cpu"
seeds_in_run = sorted({t.rsplit("-s", 1)[1] for t in tags}) or ["1"]
run_id = f"{time.strftime('%Y%m%d-%H%M')}_{A.where}_{gpu}_replica-bert-{'-'.join(keys) or 'none'}-s{'-'.join(seeds_in_run)}"
RUN = Path(A.out) / "runs" / run_id
for sub in ("env", "logs", "training", "results", "checkpoints"):
    (RUN / sub).mkdir(parents=True, exist_ok=True)

# environment
versions = sh(f"{sys.executable} -c \"import torch, transformers, numpy, pandas, scipy; print('torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__)\"")
(RUN / "env" / "pip_freeze.txt").write_text(sh(f"{sys.executable} -m pip freeze 2>/dev/null || uv pip freeze --python {sys.executable}"))
(RUN / "env" / "nvidia_smi.txt").write_text(sh("nvidia-smi"))
(RUN / "env" / "java_version.txt").write_text(sh("java -version 2>&1"))
(RUN / "env" / "system.txt").write_text(f"{platform.platform()}\npython {sys.version}\n{sh('nproc')} cpus\n{sh('free -g | sed -n 2p')}\n")

# logs
for src in [REPO / "logs_n16", TD / "n16_training" / "n16_progress.log", *sorted(REPO.glob("replica_*.log")),
            *sorted(REPO.glob("stage_*.log")), *[Path(x) for x in A.extra_logs]]:
    if src.is_dir():
        shutil.copytree(src, RUN / "logs" / src.name, dirs_exist_ok=True)
    elif src.exists():
        shutil.copy(src, RUN / "logs" / src.name)

# inputs and their checks
inputs = []
pool_check = REPO / "logs_n16" / "pool_md5_check.txt"
for cand in [pool_check, *[Path(x) / "pool_md5_check.txt" for x in A.extra_logs if Path(x).is_dir()]]:
    if cand.exists():
        inputs.append(("BM25 pool of TREC DL 2019, md5 against the published list", cand.read_text().strip().replace("\n", "; ")))
        break
# the data-preparation script overwrites triples_official_meta.json, so the published md5 is read from the
# metadata of a later published stage, which the replication never rewrites
tm_pub, tm_new = load(TD / "n16_training" / "triples_official_meta_n16b.json"), load(TD / "n16_training" / "triples_official_meta.json")
if tm_new:
    inputs.append(("Training triples md5", f"replica {tm_new.get('output_md5')} | published {(tm_pub or {}).get('output_md5')} | "
                   f"{'IDENTICAL' if tm_pub and tm_new.get('output_md5') == tm_pub.get('output_md5') else 'DIFFERENT FILE (compare library versions and row counts)'}"
                   f" | rows {tm_new.get('sampled')} vs {(tm_pub or {}).get('sampled')}, unique queries {tm_new.get('unique_queries')} vs {(tm_pub or {}).get('unique_queries')}"))
ref = REPO / "results/ecir/trecdl19/provenance/logs_n16/colab_script_md5.txt"
if ref.exists():
    ok = bad = 0
    for line in ref.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        if (REPO / name).exists():
            ok, bad = (ok + 1, bad) if md5(REPO / name) == h else (ok, bad + 1)
    inputs.append(("Original scripts, md5 against the authors' Colab log", f"{ok} identical, {bad} different"))
pilot = ""
for f in sorted((RUN / "logs").rglob("pilot.log")):          # only this run's pilot, not the authors' cumulative log
    hits = [l for l in f.read_text(errors="replace").splitlines() if "PILOTO" in l and "MS MARCO" in l]
    pilot = hits[-1] if hits else pilot

# training
rows = []
for t in tags:
    new, old = load(TD / "n16_training" / f"{t}.json"), load(PUB / "n16_training" / f"{t}.json")
    if new:
        shutil.copy(TD / "n16_training" / f"{t}.json", RUN / "training" / f"{t}.json")
        with open(RUN / "training" / f"{t}_curve.csv", "w") as f:
            f.write("step,loss,rank_loss,lr,minutes,p\n")
            for c in new.get("curve", []):
                f.write(f"{c.get('step')},{c.get('loss')},{c.get('rank_loss')},{c.get('lr')},{c.get('minutes')},\"{c.get('p')}\"\n")
    m, o = (new or {}).get("meta", {}), (old or {}).get("meta", {})
    rows.append(f"| {t} | {m.get('steps')} x {m.get('batch')} | {m.get('lr')} | {m.get('minutes')} ({o.get('minutes')}) | "
                f"{m.get('final_rank_loss', float('nan')):.4f} ({o.get('final_rank_loss', float('nan')):.4f}) | "
                f"{m.get('dropout_rates_learned')} ({o.get('dropout_rates_learned')}) |")
    shutil.copy(CK / f"{t}.pt", RUN / "checkpoints" / f"{t}.pt")

# results
tables = []
seed_sfx = sorted({"" if t.endswith("-s1") else "-" + t.rsplit("-", 1)[1] for t in tags})     # "" for seed 1, "-s2", ...
for k, suf in [(k, s) for k in keys for s in seed_sfx]:
    for name in (f"cohen-bert-{k}-B-vs-D{suf}", f"cohen-bert-{k}-B-self{suf}"):
        if (TD / name).exists() and (TD / name / "trecdl19_crossenc_meta.json").exists() and \
                (load(TD / name / "trecdl19_crossenc_meta.json") or {}).get("source") == "replica":
            shutil.copytree(TD / name, RUN / "results" / name, dirs_exist_ok=True)
    s = load(TD / f"replica_{k}{suf}_summary.json")
    if s:
        shutil.copy(TD / f"replica_{k}{suf}_summary.json", RUN / "results" / f"replica_{k}{suf}_summary.json")
        for name, v in s.items():
            if name == "msmarco_dev":
                tables.append(f"\n**MS MARCO dev, MRR@10 (BERT-{k.upper()}{suf})**\n\n| model | published | replica |\n|---|---|---|\n" + "\n".join(
                    f"| {tag} | {json.dumps(v['published'].get(tag))} | {json.dumps(r)} |" for tag, r in v["replica"].items()))
                continue
            tab = v["table"]
            tables.append(f"\n**{name}**\n\n| quantity | published | replica | difference |\n|---|---|---|---|\n" + "\n".join(
                f"| {q} | {tab['published'][q]:.4f} | {tab['replica'][q]:.4f} | {tab['diff'][q]:+.4f} |" for q in tab["published"])
                + f"\n\nSpearman correlation per document between replica and published scores: {json.dumps({a: round(b, 4) for a, b in v['spearman'].items()})}")
for f in (TD / "n16_msmarco_dev.json", TD / "n16_msmarco_dev_perquery.csv", *TD.glob("replica_msmarco_dev_*.json"),
          *TD.glob("replica_training_quality_*.csv")):
    if f.exists():
        shutil.copy(f, RUN / "results" / f.name)

# effects: each line checks that something actually happened in the run, read from its outputs, not from its settings
effects = []
flags = load(TD / "replica_runtime_flags.json") or {}
if flags:
    shutil.copy(TD / "replica_runtime_flags.json", RUN / "results" / "replica_runtime_flags.json")
    effects.append(("Deterministic algorithms enabled in PyTorch (read back at run time)", str(flags.get("deterministic_algorithms_enabled")),
                    "requested: " + os.environ.get("DETERMINISTIC", "0")))
for t in tags:
    new = load(TD / "n16_training" / f"{t}.json") or {}
    curve, meta = new.get("curve", []), new.get("meta", {})
    every = int(flags.get("save_every_steps", 0) or 0)
    if every:
        got = len(list((CK / "intermediate").glob(f"{t}-step*.pt"))); want = int(meta.get("steps", 0)) // every
        effects.append((f"{t}: intermediate checkpoints on disk", str(got), f"expected {want}: {'OK' if got == want else 'MISMATCH'}"))
    if curve:
        effects.append((f"{t}: training loss went down", f"{curve[0]['rank_loss']:.4f} -> {curve[-1]['rank_loss']:.4f}",
                        "OK" if curve[-1]["rank_loss"] < curve[0]["rank_loss"] or len(curve) == 1 else "CHECK"))
    if "-B-" in t and curve:
        reg = sum(c["loss"] - c["rank_loss"] for c in curve) / len(curve)
        effects.append((f"{t}: dropout regulariser contributes to the loss (mean of loss minus ranking loss)", f"{reg:+.6f}",
                        "OK, non-zero" if abs(reg) > 0 else "ZERO: Concrete Dropout term inactive"))
        effects.append((f"{t}: dropout rates moved from their initial value 0.1", str(meta.get("dropout_rates_learned")),
                        "OK" if any(abs(x - 0.1) > 1e-4 for x in meta.get("dropout_rates_learned", [0.1])) else "UNCHANGED"))
for k, suf in [(k, s) for k in keys for s in seed_sfx]:
    d = TD / f"cohen-bert-{k}-B-self{suf}"
    if (d / "trecdl19_crossenc_candidates.csv").exists():
        import csv
        sig = sorted(float(r["ce_sigma"]) for r in csv.DictReader(open(d / "trecdl19_crossenc_candidates.csv")))
        effects.append((f"bert-{k}{suf}: MC sampling produced a spread (median and minimum of sigma over {len(sig)} documents)",
                        f"{sig[len(sig) // 2]:.4f}, {sig[0]:.4f}", "OK" if sig[0] > 0 else "ZERO sigma: sampling inactive"))
        npy = list(d.glob("trecdl19_crossenc_samples_T*.npy"))
        effects.append((f"bert-{k}{suf}: sample file", npy[0].name if npy else "missing", f"{npy[0].stat().st_size} bytes" if npy else "MISSING"))

files = [(str(p.relative_to(RUN)), p.stat().st_size, md5(p)) for p in sorted(RUN.rglob("*")) if p.is_file()]
manifest = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "where": A.where, "gpu": gpu, "versions": versions,
            "models": tags, "code_md5": A.code_version, "deterministic": os.environ.get("DETERMINISTIC", "0"), "save_every": os.environ.get("SAVE_EVERY", "0"), "inputs": dict(inputs), "effects": [list(e) for e in effects], "pilot": pilot, "note": A.note,
            "files": [{"path": a, "bytes": b, "md5": c} for a, b, c in files]}
json.dump(manifest, open(RUN / "manifest.json", "w"), indent=1)
nl = "\n"
report = f"""# Run report: {run_id}

- **Created:** {manifest['created']}
- **Machine:** {A.where}, GPU {gpu}, {platform.platform()}
- **Software:** {versions}
- **Published runs used:** NVIDIA L4, torch 2.11.0+cu130, transformers 5.18.0, Java 21, Pyserini 2.4.0
- **Code version (git commit or package md5):** {A.code_version or "not recorded"} | deterministic mode: {os.environ.get("DETERMINISTIC", "0")} | intermediate checkpoints every: {os.environ.get("SAVE_EVERY", "0")} steps
- **Models trained in this run:** {', '.join(tags) or 'none yet'}
- **Note:** {A.note or 'none'}

## Inputs and checks

| Input | Check |
|---|---|
{nl.join(f'| {a} | {b} |' for a, b in inputs) or '| (none recorded) | |'}
| Pilot (6,000 steps, BERT-L2 D, MS MARCO dev) | {pilot or 'not found'} (published: MRR@10 BM25 0.1746, model 0.2447) |

## Effects verified from the outputs

These lines check what happened, not what was configured.

| Check | Observed | Verdict |
|---|---|---|
{nl.join(f'| {a} | {b} | {c} |' for a, b, c in effects) or '| (nothing to check yet) | | |'}

## Training (published value in parentheses)

| Model | Steps x batch | Learning rate | Minutes | Final ranking loss | Learned dropout rates |
|---|---|---|---|---|---|
{nl.join(rows) or '| (no checkpoint found) | | | | | |'}

Loss curves: `training/<model>_curve.csv` (100 points per model). Ranking quality, calibration and uncertainty statistics along training, measured on intermediate checkpoints: `results/replica_training_quality_<arch>.csv` (present when the run saved them).

## Results: published against replica
{nl.join(tables) or nl + 'No comparison summary found yet.'}

## What is in this folder

| Folder | Content |
|---|---|
| `env/` | pip freeze, GPU, Java version, system |
| `logs/` | every log of the data stages, the pilot, the training and the analysis. `n16_progress.log` is cumulative: it starts with the authors' published entries and this run's entries are at the end |
| `training/` | per-model metadata and loss curves |
| `results/` | per-document scores, the 150 Monte Carlo samples per document (`.npy`), per-query metrics, summaries |
| `checkpoints/` | trained weights |
| `manifest.json` | this report in machine-readable form, with size and md5 of each of the {len(files)} files |
"""
(RUN / "RUN_REPORT.md").write_text(report)
print(report[:1500]); print("...\nrun folder:", RUN)
