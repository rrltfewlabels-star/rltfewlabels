#!/bin/bash
# One status snapshot: the local replication, the Choppy control, and the latest Colab session as seen through Drive.
date '+%d %b %H:%M'
echo "--- local"; tail -6 ~/replica_cohen/logs/status.txt | cut -c1-230
tail -1 ~/rlt-few-labels/out/p3_choppy_full.log | cut -c1-120
tail -2 ~/replica_cohen/bc-rag-app/results/ecir/trecdl19/n16_training/n16_progress.log 2>/dev/null | cut -c1-170
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
systemctl --user is-active cohen-choppy cohen-replica cohen-extras cohen-report | tr '\n' ' '; echo
D=~/GoogleDrive/replica_cohen; s=$(cat $D/LATEST_SESSION.txt 2>/dev/null); L=$D/sessions/$s/live
echo "--- colab session $s"; head -2 $L/HEARTBEAT.txt 2>/dev/null
sed -n '/--- stage status/,/--- last training/p' $L/HEARTBEAT.txt 2>/dev/null | grep -v '^---' | cut -c1-200
tail -3 $L/n16_progress.log 2>/dev/null | cut -c1-200
grep -h -E "PILOTO|REPLICA|Traceback|Error|FAILED|ERRO" $L/stage_data_pilot.log $L/replica_l2.log $L/replica_l4.log 2>/dev/null | tail -8 | cut -c1-220
ls $D/sessions/$s/runs 2>/dev/null | tail -3; ls $D/sessions/$s/*.zip 2>/dev/null | tail -3
