#!/usr/bin/env bash
# Third confirmation (p28_PREESPECIFICACION.md): BM25 pools of the four unused collections, scores of the
# three re-rankers and the few-label analysis. Runs stage by stage and skips what is already done.
set -u
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 JAVA_TOOL_OPTIONS="-Xmx3g" TOKENIZERS_PARALLELISM=false
AP="$(cd "$(dirname "$0")/.." && pwd)"; H="$HOME/replica_cohen"; R="$H/ood4"; LOG="$R/log.txt"
PYS="$HOME/.venvs/cohen_pyserini/bin/python"; PY="$HOME/.venvs/cohen_replica/bin/python"
mkdir -p "$R/pools"; say() { echo "$(date '+%d %H:%M:%S') $*" | tee -a "$LOG"; }
BRIGHT="aops biology earth-science economics leetcode pony psychology robotics stackoverflow sustainable-living theoremqa-questions theoremqa-theorems"
SPECS="signal1m=beir-v1.0.0-signal1m.flat:beir-v1.0.0-signal1m-test"
for b in $BRIGHT; do SPECS="$SPECS bright-$b=bright-$b:bright-$b"; done
SPECS="$SPECS miracl-en=miracl-v1.0-en:miracl-v1.0-en-dev bioasq=beir-v1.0.0-bioasq.flat:beir-v1.0.0-bioasq-test"
say "[p28] START pools"
for s in $SPECS; do
  (cd "$AP/colab" && "$PYS" pools_generic.py "$R/pools" "$s" 2>&1 | grep -v -i "warn\|INFO \|incubat\|Picked up" | cut -c1-600 >> "$LOG"); say "[p28] pool ${s%%=*} exit=$?"
done
NAMES=$(for d in "$R"/pools/*/; do [ -f "$d/meta.json" ] && basename "$d"; done | paste -sd,)
say "[p28] pools built: $NAMES"
for spec in "cross-encoder/ms-marco-MiniLM-L-6-v2 minilm6 128" "BAAI/bge-reranker-base bgebase 48"; do
  set -- $spec
  for n in ${NAMES//,/ }; do
    [ -f "$R/out_$2/${n}_s1_candidates.csv" ] && continue
    "$PY" -W ignore "$AP/colab/score_public_reranker.py" --model "$1" --tag "$2" --batch "$3" --pool "$R/pools/$n/pool_top200.jsonl" \
      --queries "$R/pools/$n/queries.json" --qrels "$R/pools/$n/qrels.csv" --out "$R/out_$2" --name "$n" 2>&1 | tail -2 | cut -c1-300 >> "$LOG"
  done; say "[p28] scored $2"
done
(cd "$AP" && CKPT="$H/n16_ckpt" REPO_DIR="$H/bc-rag-app" "$PY" -W ignore p14_out_of_domain.py --pools "$R/pools" --ckpt "$H/n16_ckpt" --out "$R/out" --scratch "$R/scratch" \
  --seeds 1 --datasets "$NAMES" --no-truncation --no-analysis 2>&1 | grep -i "scored\|error\|Traceback" | cut -c1-300 >> "$LOG"); say "[p28] scored l2"
for o in out out_minilm6 out_bgebase; do
  (cd "$AP" && "$PY" -W ignore p22_few_label_confirmation.py --root "$R" --sets "$NAMES" --group-prefix bright- --outdir "$o" --tag "p28_$o" > "out/p28_confirmation_$o.txt" 2>&1); say "[p28] analysis $o exit=$?"
done
say "[p28] END"
