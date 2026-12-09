#!/usr/bin/env bash
#
# One-shot dataset preparation for the high-dimension bench tiers.
# Reads $DATASET_ROOT (same variable the workflow uses) and writes to
# $DATASET_ROOT/high-d/<d>/. Idempotent: each tier checks for an
# existing triplet and skips if present.
#
# Tier sources:
#
#   1536D: ann-benchmarks dbpedia-openai-1000k-angular (1M x 1536,
#          OpenAI text-embedding-ada-002 over DBpedia entities, the
#          canonical public 1536D evaluation corpus).
#
#   3072D: no widely-published evaluation corpus exists today, so we
#          synthesize a 100k x 3072 angular dataset deterministically
#          (seeded N(0,1), L2-normalised, exact top-100 truth) with the
#          bench-vector-dataset binary.
#
#   4096D / 8192D: same synthetic path. Useful as a stress probe on
#          the distance kernel + cache-footprint side; switch out for
#          real corpora once available.
#
# Usage:
#
#   DATASET_ROOT=/srv/coordinode-bench/datasets ./fetch_high_d.sh 1536
#   DATASET_ROOT=/srv/coordinode-bench/datasets ./fetch_high_d.sh all
#
# Needs curl, Node.js and the repository's node packages (`yarn install` at
# the repository root) for the 1536D tier, and cargo for the synthetic ones.
# Disk usage at the four tiers combined: ~30 GB. Each synthetic tier
# downloads nothing; the 1536D tier pulls ~6 GB once.

set -euo pipefail

if [ -z "${DATASET_ROOT:-}" ]; then
  echo "DATASET_ROOT not set; aborting." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BENCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HIGH_D_ROOT="$DATASET_ROOT/high-d"
mkdir -p "$HIGH_D_ROOT"

# present <dir> <prefix>: the triplet is already in place.
present() {
  [ -f "$1/$2_base.fvecs" ] && [ -f "$1/$2_query.fvecs" ] && [ -f "$1/$2_groundtruth.ivecs" ]
}

prepare_1536() {
  local dir="$HIGH_D_ROOT/1536" prefix=dbpedia-openai-1M-1536
  if present "$dir" "$prefix"; then
    echo "$dir: present, skipped"
    return
  fi
  mkdir -p "$dir"
  local hdf5="$dir/source.hdf5"
  if [ ! -s "$hdf5" ]; then
    curl -fL --retry 3 -o "$hdf5.part" https://ann-benchmarks.com/dbpedia-openai-1000k-angular.hdf5
    mv "$hdf5.part" "$hdf5"
  fi
  node "$SCRIPT_DIR/hdf5-to-fvecs.ts" --hdf5 "$hdf5" --out-dir "$dir" --prefix "$prefix"
}

# synthetic <d> <n-train>: a seeded angular dataset with exact top-100 truth.
synthetic() {
  ( cd "$BENCH_DIR" && cargo build --release --locked --bin bench-vector-dataset )
  "$BENCH_DIR/target/release/bench-vector-dataset" \
    --d       "$1" \
    --n-train "$2" \
    --n-test  1000 \
    --k       100 \
    --output  "$HIGH_D_ROOT/$1" \
    --prefix  "synthetic-$1"
}

prepare_3072() { synthetic 3072 100000; }
prepare_4096() { synthetic 4096 100000; }
prepare_8192() { synthetic 8192 50000; }

case "${1:-all}" in
  1536) prepare_1536 ;;
  3072) prepare_3072 ;;
  4096) prepare_4096 ;;
  8192) prepare_8192 ;;
  all)
    prepare_1536
    prepare_3072
    prepare_4096
    prepare_8192
    ;;
  *)
    echo "usage: $0 [1536|3072|4096|8192|all]" >&2
    exit 1
    ;;
esac

echo "high-d datasets ready under $HIGH_D_ROOT"
