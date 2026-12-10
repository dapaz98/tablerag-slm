#!/usr/bin/env bash
#
# Downloads the datasets used in this project. They are NOT redistributed in
# this repository: each is fetched from its original source, under its own
# license.
#
#   WikiTableQuestions  Pasupat & Liang (2015)  — CC BY-SA 4.0
#   OTT-QA              Chen et al. (2021)      — MIT (see upstream repo)
#
# Usage:  bash scripts/download_data.sh
# Needs:  curl, unzip, ~250 MB of free disk space.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW" "$ROOT/data/processed" "$ROOT/data/databases"

WTQ_URL="https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip"
OTTQA_TABLES_URL="https://raw.githubusercontent.com/wenhuchen/OTT-QA/master/data/traindev_tables.json"
OTTQA_DEV_URL="https://raw.githubusercontent.com/wenhuchen/OTT-QA/master/released_data/dev.json"

# Expected sizes in bytes, as published at the time of the paper.
WTQ_BYTES=29267445
OTTQA_TABLES_BYTES=37815000
OTTQA_DEV_BYTES=800086

fetch () {  # fetch <url> <destination> <expected bytes>
  local url="$1" dest="$2" want="$3"
  if [[ -f "$dest" && "$(stat -c%s "$dest")" == "$want" ]]; then
    echo "  already present, skipping: ${dest#$ROOT/}"
    return
  fi
  echo "  downloading $(basename "$dest") ..."
  curl -fL --progress-bar -o "$dest" "$url"
  local got; got="$(stat -c%s "$dest")"
  if [[ "$got" != "$want" ]]; then
    echo "  WARNING: ${dest#$ROOT/} is $got bytes, expected $want." >&2
    echo "  The upstream file may have changed; results may not match the paper." >&2
  fi
}

echo "==> WikiTableQuestions"
fetch "$WTQ_URL" "$RAW/WikiTableQuestions-1.0.2-compact.zip" "$WTQ_BYTES"
if [[ ! -d "$RAW/WikiTableQuestions/data" ]]; then
  echo "  extracting ..."
  unzip -q -o "$RAW/WikiTableQuestions-1.0.2-compact.zip" -d "$RAW"
  # the archive unpacks as WikiTableQuestions-1.0.2/
  if [[ -d "$RAW/WikiTableQuestions-1.0.2" ]]; then
    rm -rf "$RAW/WikiTableQuestions"
    mv "$RAW/WikiTableQuestions-1.0.2" "$RAW/WikiTableQuestions"
  fi
fi

echo "==> OTT-QA"
mkdir -p "$RAW/OTT-QA/released_data"
fetch "$OTTQA_TABLES_URL" "$RAW/OTT-QA/traindev_tables.json"        "$OTTQA_TABLES_BYTES"
fetch "$OTTQA_DEV_URL"    "$RAW/OTT-QA/released_data/dev.json"      "$OTTQA_DEV_BYTES"

echo
echo "Done. Next step — build the SQLite database used by the WTQ pipeline:"
echo "    python -m src.preprocessing.build_wtq_database"
