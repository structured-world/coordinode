#!/usr/bin/env bash
# Start the delivery of release <tag>, or continue the one already started:
# left alone while it runs or once it succeeded, otherwise only its failed
# jobs run again, never the channels it already delivered. A new delivery
# starts only when the list of the tag's runs was read and is empty: a list
# that could not be read fails this step and starts nothing.
#
# Usage: start_delivery.sh <tag>   (GITHUB_REPOSITORY and GH_TOKEN set)
set -euo pipefail
tag="$1"

runs=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow release.yml --branch "$tag" \
  --limit 1 --json databaseId,status,conclusion)
count=$(jq 'length' <<<"$runs")
if [[ "$count" -eq 0 ]]; then
  echo "no delivery of $tag yet: starting it"
  gh workflow run release.yml --repo "$GITHUB_REPOSITORY" --ref "$tag"
  exit 0
fi
run=$(jq -r '.[0].databaseId' <<<"$runs")
status=$(jq -r '.[0].status' <<<"$runs")
conclusion=$(jq -r '.[0].conclusion' <<<"$runs")
if [[ "$status" != completed ]]; then
  echo "the delivery of $tag (run $run) is still running"
elif [[ "$conclusion" == success ]]; then
  echo "the delivery of $tag (run $run) is done"
else
  echo "the delivery of $tag (run $run) ended $conclusion: its failed jobs run again"
  gh run rerun "$run" --repo "$GITHUB_REPOSITORY" --failed
fi
