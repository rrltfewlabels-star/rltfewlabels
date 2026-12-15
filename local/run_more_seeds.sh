#!/bin/bash
# Additional seeds of the BERT-L2 replication on this workstation, followed by the extra experiments
# (TREC DL 2020, full-network dropout), the list-truncation confirmation and the run report for them.
# Usage: SEEDS=2,3 bash run_more_seeds.sh   (KEYS=l4 runs the same pipeline for BERT-L4)
set -u
SEEDS=${SEEDS:-2,3}
KEYS=${KEYS:-l2}
SRC=$HOME/rlt-few-labels
WORK=$HOME/replica_cohen; APP=$WORK/bc-rag-app; LOG=$WORK/logs; TAG=$KEYS-seeds-${SEEDS//,/-}
export CKPT=$WORK/n16_ckpt TRIPLES=$WORK/n16_triples_official.parquet REPO=$APP REPO_DIR=$APP TOKENIZERS_PARALLELISM=false
export SAVE_EVERY=5000 DETERMINISTIC=1 REPLICA_KEYS=$KEYS REPLICA_SEEDS=$SEEDS
PY=$HOME/.venvs/cohen_replica/bin/python
st(){ echo "$(date '+%d %H:%M:%S') [$TAG] $*" | tee -a "$LOG/status.txt"; }
gpu_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
cp "$SRC"/colab/*.py "$SRC/local/extras_after_replica.py" "$SRC/p1_erce_holm.py" "$SRC/p2_sigma_information.py" "$APP/"
st "waiting for the GPU (used now: $(gpu_used) MiB)"
while [ "$(gpu_used)" -gt 1500 ]; do sleep 60; done
cd "$APP" || exit 1
st "training start"
"$PY" -u run_replica_l2.py > "$LOG/replica_l2_$TAG.log" 2>&1; rc=$?; st "replica exit=$rc"
[ $rc -eq 0 ] || exit 1
"$PY" -u "$SRC/local/extras_after_replica.py" --keys "$KEYS" --seeds "$SEEDS" > "$LOG/extras_$TAG.log" 2>&1; st "extras exit=$?"
"$PY" make_run_report.py --where local --out "$SRC" --extra-logs "$LOG" --note "Local replication, seeds $SEEDS added (the folder is cumulative)" > "$LOG/run_report_$TAG.log" 2>&1; st "run report exit=$?"
cd "$SRC" || exit 1
for s in ${SEEDS//,/ }; do
  "$HOME/.venvs/c2c4/bin/python" -u p4_choppy_confirm.py --key "$KEYS" --seed "$s" --tag "full_${KEYS}_s$s" > "out/p4_choppy_full_${KEYS}_s$s.log" 2>&1; st "p4 seed $s exit=$?"
done
st "END"
