# CoordiNode image: the server built against Debian's glibc, on a slim Debian
# base that carries a shell and the tools operators use around it (backup and
# restore archives, transfers, process inspection).
#
# Build context is the repository root:
#   docker build -t coordinode .
#
# Proto files are in the `proto/` git submodule. Run `git submodule update --init`
# before building if proto/ is empty.

# A binary built already goes in as it is, and nothing is compiled: a
# directory holding it as `coordinode` takes the place of the `server` stage.
# It has to be built against the glibc of the runtime stage's Debian release.
#   docker build --build-context server=<directory> -t coordinode .

# ─── Toolchain ───────────────────────────────────────────────────────
# The official Rust image with cargo-chef, on the same Debian release as the
# runtime stage, so the binary links against the glibc it runs with.
#
# The build uses the image's own toolchain. rust-toolchain.toml is not copied:
# it names the channel, the image has its toolchain under the version number,
# and rustup would download the same toolchain a second time.
FROM lukemathwalker/cargo-chef:latest-rust-1-trixie AS rust

# mold: the project's cargo config links with it on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libprotobuf-dev \
        mold \
        protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# SYMBOLS=1 keeps the symbol table and line tables, same optimisation, so a
# profiler attached to the running server names functions:
#   docker build --build-arg SYMBOLS=1 -t coordinode:symbols .
# Set for every cargo call below: dependencies compiled under other settings
# than the server would be compiled again with it.
ARG SYMBOLS=0
RUN if [ "$SYMBOLS" = 1 ]; then \
        printf '[profile.release]\nstrip = "none"\ndebug = "line-tables-only"\n' \
            >> "$CARGO_HOME/config.toml"; \
    fi

# ─── Recipe ──────────────────────────────────────────────────────────
# The manifests and the lock file without the workspace's own code or version.
# Any edit runs this stage; the recipe differs only when a dependency does.
FROM rust AS recipe
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
# A workspace member: cargo needs its manifest to resolve the workspace.
COPY tests/ tests/
RUN cargo chef prepare --recipe-path /recipe.json

# ─── Build ───────────────────────────────────────────────────────────
FROM rust AS builder

# The cargo config selects the mold linker for Linux targets.
COPY .cargo/config.toml .cargo/config.toml

# The dependencies, in a layer of their own that an edit of the code keeps.
COPY --from=recipe /recipe.json /recipe.json
RUN cargo chef cook --locked --release --bin coordinode --recipe-path /recipe.json

COPY proto/ proto/
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY tests/ tests/

# The release profile links with fat LTO. The REST/JSON proxy (port 7081) is
# embedded via the rest-proxy feature (default).
RUN cargo build --locked --release --bin coordinode \
    && cp target/release/coordinode /coordinode

# ─── Server binary ───────────────────────────────────────────────────
FROM scratch AS server
COPY --from=builder /coordinode /coordinode

# ─── Runtime ─────────────────────────────────────────────────────────
FROM debian:trixie-slim

LABEL org.opencontainers.image.title="CoordiNode"
LABEL org.opencontainers.image.description="Distributed graph+vector database"
LABEL org.opencontainers.image.vendor="Dmitry Prudnikov"
LABEL org.opencontainers.image.authors="Dmitry Prudnikov <mail@polaz.com>"
LABEL org.opencontainers.image.licenses="AGPL-3.0-only"
LABEL org.opencontainers.image.source="https://github.com/structured-world/coordinode"

# A shell and the tools a backup, a restore or an investigation needs inside
# the container: archives and their compressors, a client to move dumps,
# process inspection, CA roots for TLS and time zones for timestamps.
#
# The server runs unprivileged: code that took over the process does not hold
# root in the container. uid 65532 owns the data directory, and a named volume
# mounted there starts out owned by it too.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        gzip \
        less \
        procps \
        tar \
        tzdata \
        xz-utils \
        zstd \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 65532 coordinode \
    && useradd --system --uid 65532 --gid coordinode --home-dir /data \
         --shell /bin/bash coordinode \
    && install -d -o coordinode -g coordinode -m 0750 /data

COPY --from=server --chmod=0755 /coordinode /usr/local/bin/coordinode

USER coordinode
WORKDIR /data

VOLUME ["/data"]

# Ports:
#   7080 - gRPC (native API + inter-node)
#   7081 - HTTP/REST (S3, GraphQL, management)
#   7082 - Bolt (Neo4j wire protocol)
#   7083 - WebSocket (subscriptions)
#   7084 - HTTP (Prometheus /metrics, /health, /ready)
EXPOSE 7080 7081 7082 7083 7084

# Healthy once the server answers /ready on its ops port: 503 while starting
# and while draining. A server run with --config is checked with the same file
# (`healthcheck --config FILE`); one run with another --ops-addr, with that
# address (`healthcheck --ops-addr 127.0.0.1:PORT`).
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["coordinode", "healthcheck"]

ENTRYPOINT ["coordinode"]
# The image chooses no client access: the server refuses to start until the
# run names one, with a mounted --config file or on the command line, e.g.
#   docker run ... coordinode serve --addr [::]:7080 --data /data --client-access trusted
# (trusted only behind ports published to loopback or a network you control).
CMD ["serve", "--addr", "[::]:7080", "--data", "/data"]
