#!/bin/bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/home/yandex/MLWG2026/ofeksapir}
MODEL_DIR="$PROJECT_ROOT/models/fasttext"
ARCHIVE="$MODEL_DIR/cc.en.300.bin.gz"
MODEL="$MODEL_DIR/cc.en.300.bin"
URL="https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz"

mkdir -p "$MODEL_DIR"

if [[ -f "$MODEL" ]]; then
  echo "fastText model already present: $MODEL"
  exit 0
fi

command -v wget >/dev/null || {
  echo "ERROR: wget is required for resumable fastText download" >&2
  exit 1
}

echo "Downloading official Common Crawl English fastText model (~4.5 GB compressed)"
wget -c "$URL" -O "$ARCHIVE"
gzip -dkf "$ARCHIVE"

if [[ ! -s "$MODEL" ]]; then
  echo "ERROR: unpacked model is missing or empty: $MODEL" >&2
  exit 1
fi
echo "Ready: $MODEL"
