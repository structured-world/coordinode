#!/usr/bin/env bash
# Build the image from source natively for a Docker daemon's own platform, or
# take one built already, and smoke-test it:
#   - it is an image of that platform;
#   - the binary reports its version;
#   - the image as shipped refuses to start until a run names its client
#     access;
#   - a container started from it becomes healthy by the image's own
#     HEALTHCHECK;
#   - `coordinode healthcheck --config` inside a container probes the ops
#     address the server's config file sets, and a bare `healthcheck` there
#     fails because nothing listens on the default one.
# Everything the check creates (containers, image, the buildx builder with its
# cache, the temporary config) is removed afterwards, whatever the outcome, so
# a shared machine keeps nothing. An image it was given stays.
#
# Usage:
#   scripts/docker-check.sh                    # the local Docker daemon
#   scripts/docker-check.sh ssh://user@host    # a remote daemon over SSH;
#                                              # the build context is sent from here
#   scripts/docker-check.sh --image REF --version V [ssh://user@host]
#                                              # the image REF as it is, which
#                                              # has to hold the server V
#
# Run it once per architecture on a machine of that architecture: an emulated
# build is slow enough to hide nothing and to prove nothing about native code.

set -euo pipefail

GIVEN=""
VERSION=""
while [[ "${1:-}" == --* ]]; do
    case "$1" in
        --image) GIVEN="${2:?--image takes an image reference}" ;;
        --version) VERSION="${2:?--version takes a version}" ;;
        *)
            echo "unknown option $1" >&2
            exit 1
            ;;
    esac
    shift 2
done
if [[ -n "$GIVEN" && -z "$VERSION" ]]; then
    echo "--image needs --version: the server the image has to hold" >&2
    exit 1
fi
ENDPOINT="${1:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ID="coordinode-check-$$"
IMAGE="${GIVEN:-coordinode:${RUN_ID}}"

# Every docker call, buildx included, talks to the one daemon: a builder
# created against a separate endpoint would still `--load` into the local one.
if [[ -n "$ENDPOINT" ]]; then
    export DOCKER_HOST="$ENDPOINT"
fi

CONTAINERS=()
CONFIG=""
cleanup() {
    # The `+` form keeps an empty array from tripping `set -u` on bash 3.
    # Each with the anonymous volume the image's VOLUME gave it.
    for id in ${CONTAINERS[@]+"${CONTAINERS[@]}"}; do
        docker rm -f --volumes "$id" >/dev/null 2>&1 || true
    done
    if [[ -z "$GIVEN" ]]; then
        docker image rm -f "$IMAGE" >/dev/null 2>&1 || true
        docker buildx rm --force "$RUN_ID" >/dev/null 2>&1 || true
    fi
    if [[ -n "$CONFIG" ]]; then
        rm -f "$CONFIG"
    fi
}
trap cleanup EXIT

fail() {
    local id="$1"
    shift
    docker logs "$id" >&2 || true
    echo "$*" >&2
    exit 1
}

# Wait up to 60 s for container `$1` to answer `coordinode healthcheck` with
# the remaining arguments.
wait_check() {
    local id="$1"
    shift
    for _ in $(seq 1 60); do
        if docker exec "$id" coordinode healthcheck "$@" >/dev/null 2>&1; then
            return 0
        fi
        if [[ "$(docker inspect -f '{{.State.Running}}' "$id")" != "true" ]]; then
            fail "$id" "the server exited before it became ready"
        fi
        sleep 1
    done
    fail "$id" "coordinode healthcheck $* did not pass within 60 s"
}

PLATFORM="linux/$(docker version --format '{{.Server.Arch}}')"
if [[ -z "$GIVEN" ]]; then
    if [[ -z "$(ls -A "$ROOT/proto" 2>/dev/null)" ]]; then
        echo "proto/ is empty: run 'git submodule update --init' first" >&2
        exit 1
    fi
    echo "==> building $IMAGE for $PLATFORM on ${ENDPOINT:-the local daemon}"
    # A builder of its own, so its cache is this run's alone and goes with it.
    docker buildx create --name "$RUN_ID" --driver docker-container >/dev/null
    docker buildx build --builder "$RUN_ID" --platform "$PLATFORM" \
        --progress plain --tag "$IMAGE" --load "$ROOT"
fi

echo "==> platform"
IMAGE_PLATFORM="$(docker image inspect -f '{{.Os}}/{{.Architecture}}' "$IMAGE")"
if [[ "$IMAGE_PLATFORM" != "$PLATFORM" ]]; then
    echo "$IMAGE is for $IMAGE_PLATFORM, the daemon runs $PLATFORM" >&2
    exit 1
fi

echo "==> version"
REPORTED="$(docker run --rm "$IMAGE" version)"
echo "$REPORTED"
if [[ -n "$VERSION" && "${REPORTED%%$'\n'*}" != "coordinode v$VERSION" ]]; then
    echo "the image holds another server than $VERSION" >&2
    exit 1
fi

echo "==> the image chooses no client access"
# Started as shipped, the server refuses to run until the operator names the
# access, and says so. A server that came up instead would run until the
# container is removed, so the wait is bounded and the container is this
# check's own, removed with the rest.
UNCHOSEN_ID="$(docker create "$IMAGE")"
CONTAINERS+=("$UNCHOSEN_ID")
docker start "$UNCHOSEN_ID" >/dev/null
for _ in $(seq 1 60); do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$UNCHOSEN_ID")" != "true" ]]; then
        break
    fi
    sleep 1
done
if [[ "$(docker inspect -f '{{.State.Running}}' "$UNCHOSEN_ID")" == "true" ]]; then
    fail "$UNCHOSEN_ID" "the image started without a chosen client access"
fi
if [[ "$(docker inspect -f '{{.State.ExitCode}}' "$UNCHOSEN_ID")" == "0" ]]; then
    fail "$UNCHOSEN_ID" "the image exited cleanly without a chosen client access"
fi
if [[ "$(docker logs "$UNCHOSEN_ID" 2>&1)" != *"client_access is not set"* ]]; then
    fail "$UNCHOSEN_ID" "the image refused to start for another reason"
fi

echo "==> the image's HEALTHCHECK"
# Run every second here instead of on its production schedule, so the check
# exercises what a deployment relies on. The access is named, as a run must.
SERVER_ID="$(docker run -d --health-interval 1s --health-start-period 0s "$IMAGE" \
    serve --addr '[::]:7080' --data /data --client-access trusted)"
CONTAINERS+=("$SERVER_ID")
healthy=false
for _ in $(seq 1 60); do
    status="$(docker inspect -f '{{.State.Health.Status}}' "$SERVER_ID" 2>&1)" ||
        fail "$SERVER_ID" "docker inspect could not read the health state: $status"
    case "$status" in
        healthy)
            healthy=true
            break
            ;;
        # The check has not passed yet; poll again.
        starting) ;;
        unhealthy) fail "$SERVER_ID" "the image's health check failed" ;;
        *) fail "$SERVER_ID" "unexpected health state '$status'" ;;
    esac
    if [[ "$(docker inspect -f '{{.State.Running}}' "$SERVER_ID")" != "true" ]]; then
        fail "$SERVER_ID" "the server exited before it became healthy"
    fi
    sleep 1
done
if [[ "$healthy" != "true" ]]; then
    fail "$SERVER_ID" "the server did not become healthy within 60 s"
fi

echo "==> the shell and the operator tools"
# Backups, restores and investigations run inside the container with these.
docker exec "$SERVER_ID" bash -c \
    'for t in tar gzip zstd xz curl ps less; do command -v "$t" >/dev/null || { echo "missing: $t" >&2; exit 1; }; done' \
    || fail "$SERVER_ID" "the image lacks an operator tool"

echo "==> healthcheck --config"
# The config moves the ops port off the default; it is copied into the
# container, which works against a remote daemon too.
CONFIG="$(mktemp)"
printf 'ops_addr: "127.0.0.1:9184"\nclient_access: trusted\n' >"$CONFIG"
# mktemp makes the file 0600 and `docker cp` keeps the mode; the server runs
# as an unprivileged uid, which must be able to read it.
chmod 0644 "$CONFIG"
CONFIG_ID="$(docker create "$IMAGE" serve --config /coordinode.conf --addr '[::]:7080' --data /data)"
CONTAINERS+=("$CONFIG_ID")
docker cp "$CONFIG" "$CONFIG_ID:/coordinode.conf"
docker start "$CONFIG_ID" >/dev/null
wait_check "$CONFIG_ID" --config /coordinode.conf
if docker exec "$CONFIG_ID" coordinode healthcheck >/dev/null 2>&1; then
    fail "$CONFIG_ID" "a bare healthcheck passed although nothing listens on the default ops port"
fi

echo "==> a compressed backup through the image's shell"
# The documented recipe: a dump of a data directory streamed out compressed.
DUMP_SIZE="$(docker run --rm --entrypoint bash "$IMAGE" \
    -c 'coordinode backup --data /data --output /tmp/dump.bin --format binary >&2 \
        && zstd -q -c /tmp/dump.bin' | wc -c | tr -d ' ')"
if [[ "$DUMP_SIZE" -eq 0 ]]; then
    echo "the backup recipe produced no output" >&2
    exit 1
fi

echo "==> $PLATFORM image is healthy"
