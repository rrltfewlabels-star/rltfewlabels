#!/bin/bash
# Waits for the local replication to finish and writes its run folder with RUN_REPORT.md.
WORK=$HOME/replica_cohen; LOG=$WORK/logs
until grep -q -E "replica exit=|ERROR: (pilot|triples|dev|cd|unzip)" <(tail -n +9 "$LOG/status.txt"); do sleep 60; done
cd "$WORK/bc-rag-app" && CKPT=$WORK/n16_ckpt "$HOME/.venvs/cohen_replica/bin/python" "$HOME/rlt-few-labels/colab/make_run_report.py" \
  --where local --out "$HOME/rlt-few-labels" --extra-logs "$LOG" \
  --note "Local replication; Java 25 instead of 21; BM25 scripts run with the repository path replaced" > "$LOG/run_report.log" 2>&1
echo "$(date '+%d %H:%M:%S') RUN REPORT exit=$?" >> "$LOG/status.txt"
