#!/usr/bin/env bash
# Build tests in the ready Rust image and run them on this machine. In the
# container they would have no io_uring, and the store would take its plain
# file path instead; on the machine nothing has to be installed for them.
#
#   scripts/ci/nextest.sh <what to build> -- <what to run>
#   scripts/ci/nextest.sh --workspace --all-features -- --partition count:1/3
set -euo pipefail

in_image="$(dirname "$0")/in-image.sh"
build=()
while [ "$#" -gt 0 ] && [ "$1" != -- ]; do
  build+=("$1")
  shift
done
if [ "$#" -eq 0 ] || [ "${#build[@]}" -eq 0 ]; then
  echo "usage: $0 <what to build> -- <what to run>" >&2
  exit 2
fi
shift

work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
"$in_image" cargo nextest list --list-type binaries-only --message-format json \
  "${build[@]}" > "$work/binaries.json"
"$in_image" cargo metadata --locked --all-features --format-version 1 > "$work/cargo.json"
"$in_image" cat /opt/rust/bin/cargo-nextest > "$work/cargo-nextest"
chmod +x "$work/cargo-nextest"

"$work/cargo-nextest" nextest run \
  --binaries-metadata "$work/binaries.json" --cargo-metadata "$work/cargo.json" "$@"
