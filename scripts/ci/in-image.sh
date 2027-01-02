#!/usr/bin/env bash
# Run a command in the ready Rust image, which has the toolchain, protoc, mold
# and the cargo tools, over this checkout: at the same path and as the same
# account as outside, so what it builds runs outside as it is.
#
#   scripts/ci/in-image.sh cargo build --workspace
set -euo pipefail

image="${COORDINODE_RUST_IMAGE:-ghcr.io/structured-world/rust-ci:stable}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
# Cargo's downloads stay where the job's cache keeps them.
cargo_home="$HOME/.cargo"
mkdir -p "$cargo_home"

# What a job sets for the build goes with it. Where the toolchain is, the
# image knows.
passed=()
while IFS= read -r name; do
  case "$name" in
    CARGO_HOME | RUSTUP_*) ;;
    CARGO* | __CARGO* | RUST* | LLVM* | COORDINODE_*) passed+=(--env "$name") ;;
    *) ;; # The runner's own.
  esac
done < <(compgen -e)

exec docker run --rm \
  --user "$(id -u):$(id -g)" \
  --volume "$root:$root" \
  --volume "$cargo_home:$cargo_home" \
  --workdir "$PWD" \
  --env HOME=/tmp \
  --env CARGO_HOME="$cargo_home" \
  "${passed[@]}" \
  "$image" "$@"
