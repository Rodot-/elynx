#!/usr/bin/env bash
# Polite, resumable, sequential downloader for elynx input data.
# Usage: scripts/download_data.sh [list_file]   (default: data/download_list.txt)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIST="${1:-$ROOT/data/download_list.txt}"
grep -v '^\s*#' "$LIST" | grep -v '^\s*$' | while read -r url dest; do
  out="$ROOT/data/$dest"; mkdir -p "$(dirname "$out")"
  echo "[$(date +%T)] $url -> data/$dest"
  # one connection, resumable, rate-limited, retries with backoff
  wget -q -c --limit-rate=25m --tries=5 --waitretry=30 -O "$out" "$url" || echo "FAILED: $url"
  sleep 5
done
echo "DONE"
