#!/usr/bin/env bash
# A store with STORAGE COLUMNAR rows keeps them while a build without columnar
# support works on it: the full build leaves a row in the journal alone, the
# other one purges the journal both ways, and the full one reads the row back.
#
# Exits non-zero when a step fails, or when its test is not there to run.
set -euo pipefail

COORDINODE_COLUMNAR_HANDOFF_DIR="$(mktemp -d)"
export COORDINODE_COLUMNAR_HANDOFF_DIR
trap 'rm -r "$COORDINODE_COLUMNAR_HANDOFF_DIR"' EXIT

step() {
  local name="$1"
  shift
  scripts/ci/nextest.sh --locked -p coordinode-storage --lib "$@" \
    -- --ignore-default-filter --run-ignored only --no-tests fail \
    -E "test(/::columnar_handoff::${name}/)"
}

step step_1 --all-features
step step_2 --no-default-features --features lz4,zstd
step step_3 --all-features
