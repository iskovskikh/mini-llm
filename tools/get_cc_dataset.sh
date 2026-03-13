#!/usr/bin/env bash
# Downloads a small Common Crawl WET sample into a target directory.
# Usage: tools/get_cc_dataset.sh [output_dir]

set -euo pipefail

OUT_DIR="${1:-datasets/commoncrawl}"
WET_PATHS="${WET_PATHS:-https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-08/wet.paths.gz}"
PARALLEL="${PARALLEL:-8}"

mkdir -p "$OUT_DIR"
pushd "$OUT_DIR" >/dev/null

wget -nc "$WET_PATHS"
gzip -dk wet.paths.gz

head -n 100 wet.paths | xargs -n 1 -P "$PARALLEL" -I {} wget -c "https://data.commoncrawl.org/{}"

#head -n 100 wet.paths | while read -r path; do
#    wget -nc "https://data.commoncrawl.org/$path"
#done

popd >/dev/null
