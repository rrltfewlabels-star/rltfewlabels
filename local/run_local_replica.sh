#!/bin/bash
# Local replication of the BERT-L2 seed-1 runs on this machine (the Colab drivers hard-code /content).
# The original scripts are used unchanged, except that the two BM25 scripts get their single
# hard-coded repository path replaced on the fly; the md5 gate on the BM25 pool checks the result.
# Every stage is idempotent and appends to $LOG/status.txt.
set -u
SRC=$HOME/rlt-few-labels
WORK=$HOME/replica_cohen; APP=$WORK/bc-rag-app; LOG=$WORK/logs; mkdir -p "$LOG"
PYS=$HOME/.venvs/cohen_pyserini; PYT=$HOME/.venvs/cohen_replica
export CKPT=$WORK/n16_ckpt TRIPLES=$WORK/n16_triples_official.parquet MSMARCO_DIR=$WORK/msmarco_official
export REPO=$APP REPO_DIR=$APP JAVA_TOOL_OPTIONS="-Xlog:disable" TOKENIZERS_PARALLELISM=false
# Only a JRE is installed here (no javac); pointing JAVA_HOME at it lets pyjnius find the JVM.
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
st(){ echo "$(date '+%d %H:%M:%S') $*" | tee -a "$LOG/status.txt"; }
fail(){ st "ERROR: $*"; exit 1; }

st "START"
[ -d "$APP" ] || unzip -q "$SRC/colab/colab_replica_l2.zip" -d "$WORK" || fail "unzip"
cp "$SRC"/colab/*.py "$SRC/local/extras_after_replica.py" "$SRC/p1_erce_holm.py" "$SRC/p2_sigma_information.py" "$APP/"
export SAVE_EVERY=5000     # intermediate checkpoints, evaluated after training (see logged_training.py)
export DETERMINISTIC=1     # bitwise-reproducible training on the same machine (checked: two runs give identical weights)
cd "$APP" || fail "cd"

if ! "$PYS/bin/python" -c "import pyserini" 2>/dev/null; then
  uv venv -q "$PYS" --python 3.12 > "$LOG/uv_pyserini.log" 2>&1
  uv pip install -q --python "$PYS/bin/python" pyserini==2.4.0 >> "$LOG/uv_pyserini.log" 2>&1 || fail "pyserini install"
fi
st "pyserini env ok: $("$PYS/bin/python" -c 'import importlib.metadata as m, sys; print("pyserini", m.version("pyserini"), "python", sys.version.split()[0])' 2>&1 | tail -1) | $(java -version 2>&1 | head -1)"
if ! "$PYT/bin/python" -c "import torch, transformers, pyarrow, pytrec_eval, scipy, pandas" 2>/dev/null; then
  uv venv -q "$PYT" --python 3.12 > "$LOG/uv_train.log" 2>&1
  uv pip install -q --python "$PYT/bin/python" torch==2.11.0 transformers==5.18.0 pyarrow pandas scipy numpy pytrec-eval-terrier >> "$LOG/uv_train.log" 2>&1 || fail "training env install"
fi
st "training env ok: $("$PYT/bin/python" -c 'import torch, transformers, numpy, pandas, scipy; print("torch", torch.__version__, "transformers", transformers.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__, "cuda", torch.cuda.is_available())' 2>&1 | tail -1)"

P=results/ecir/trecdl19/bm25_pool
if [ ! -f $P/dl19_pool_top200.jsonl ]; then
  sed "s#Path('/content/bc-rag-app')#Path('$APP')#" bm25_dl19_pyserini.py > "$WORK/patched_bm25_dl19.py"
  "$PYS/bin/python" -u "$WORK/patched_bm25_dl19.py" > "$LOG/bm25_dl19.log" 2>&1; st "bm25 dl19 exit=$?"
fi
grep -E "dl19_pool_top200.jsonl|dl19_qrels.csv|dl19_queries.json|run.msmarco-v1-passage.bm25-default.dl19.txt" n15_bm25_pool_md5.txt | md5sum -c - > "$LOG/pool_md5_check.txt" 2>&1
st "pool md5: $(grep -c ': OK' "$LOG/pool_md5_check.txt") OK, $(grep -c -v ': OK' "$LOG/pool_md5_check.txt") not OK"
grep -q -v ': OK' "$LOG/pool_md5_check.txt" && fail "BM25 pool differs from the published one (see pool_md5_check.txt, bm25_dl19.log)"

if [ ! -f $P/msmarco_dev_top100.jsonl ]; then
  sed "s#Path('/content/bc-rag-app')#Path('$APP')#" bm25_msmarco_dev_pyserini.py > "$WORK/patched_bm25_dev.py"
  "$PYS/bin/python" -u "$WORK/patched_bm25_dev.py" > "$LOG/bm25_dev.log" 2>&1; st "bm25 dev exit=$? | $(tail -1 "$LOG/bm25_dev.log" | cut -c1-150)"
fi
[ -f $P/msmarco_dev_top100.jsonl ] || fail "dev pool missing"

if [ ! -f "$TRIPLES" ]; then
  "$PYT/bin/python" -u prepare_triples_official_n16.py > "$LOG/triples_official.log" 2>&1; st "triples exit=$?"
fi
[ -f "$TRIPLES" ] || fail "triples missing"
st "triples md5 $(md5sum "$TRIPLES" | cut -c1-32) | published $(python3 -c "import json;print(json.load(open('results/ecir/trecdl19/n16_training/triples_official_meta.json')).get('output_md5'))" 2>&1)"

# Wait for the Choppy control and for any other job that is holding the GPU (this machine is shared with other work).
gpu_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
st "waiting for the GPU (used now: $(gpu_used) MiB)"
while pgrep -f "p3_choppy_cheap.py --tag full" > /dev/null || [ "$(gpu_used)" -gt 1500 ]; do sleep 60; done
st "GPU free, starting pilot"
PILOT_MODELS=l2:D "$PYT/bin/python" -u run_n16_cohen_head.py --repo "$APP" --pilot 6000 > "$LOG/pilot.log" 2>&1
st "pilot exit=$? | $(grep PILOTO "$LOG/pilot.log" | tail -1 | cut -c1-200) | published: MRR@10 BM25 0.1746 | modelo 0.2447"
grep -q "PILOTO l2-D MS MARCO" "$LOG/pilot.log" || fail "pilot did not finish"

"$PYT/bin/python" -u run_replica_l2.py > "$LOG/replica_l2.log" 2>&1
st "replica exit=$?"
st "END"
