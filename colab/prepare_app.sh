#!/bin/bash
# Assemble the working directory the original Colab drivers expect, from a checkout of this repository.
# The original artifact is copied unchanged; its stage scripts are placed at the root, where the
# drivers call them by bare name; the replication scripts are added next to them.
# Usage: bash prepare_app.sh <repository checkout> <target directory, e.g. /content/bc-rag-app>
set -eu
SRC=$1; APP=$2
UP=$SRC/bc-rag-cohen-repro-pakdd2027; OWN=$SRC/analisis_propio
rm -rf "$APP"; mkdir -p "$APP"
cp -r "$UP"/. "$APP"/
P=$APP/results/ecir/trecdl19/provenance
cp "$P"/*.py "$P"/*.sh "$APP"/
cp "$P"/logs_n15/bm25_pool_md5.txt "$APP"/n15_bm25_pool_md5.txt
cp "$OWN"/colab/*.py "$OWN"/local/extras_after_replica.py "$OWN"/p1_erce_holm.py "$OWN"/p2_sigma_information.py "$APP"/
rm -f "$APP"/build_notebook.py
echo "working directory ready: $APP ($(ls "$APP" | wc -l) entries, $(du -sh "$APP" | cut -f1))"
