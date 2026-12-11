/// Resolve a path to an absolute form that protoc can consume on all platforms.
///
/// `std::path::Path::canonicalize()` on Windows returns a UNC extended-length
/// path with a `\\?\` prefix (e.g. `\\?\D:\a\...`). protoc does not understand
/// this prefix and fails with "Invalid file name pattern". Strip it so protoc
/// receives a plain absolute Windows path (`D:\a\...`).
fn canonicalize_for_protoc(path: &std::path::Path) -> std::path::PathBuf {
    match path.canonicalize() {
        Ok(p) => {
            // `to_string_lossy` is safe here: proto paths are ASCII.
            let s = p.to_string_lossy();
            if let Some(stripped) = s.strip_prefix(r"\\?\") {
                std::path::PathBuf::from(stripped)
            } else {
                p
            }
        }
        Err(_) => path.to_path_buf(),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")?;
    // Proto files are in the `proto/` submodule at the workspace root.
    // From this crate (crates/coordinode-raft/) that's ../../proto.
    let proto_root =
        canonicalize_for_protoc(&std::path::Path::new(&manifest_dir).join("../../proto"));

    let proto_root_str = proto_root.display().to_string();

    // Regenerate whenever any `.proto` under the submodule changes: the proto
    // tree lives outside the crate, so without this cargo never re-runs
    // build.rs after the submodule moves and the bindings silently go stale.
    println!("cargo:rerun-if-changed={proto_root_str}/coordinode");

    let raft_proto = format!("{proto_root_str}/coordinode/v1/replication/raft.proto");
    // Each call also writes its descriptor set: the server names the methods
    // it routes from them.
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR")?);

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .file_descriptor_set_path(out_dir.join("raft.descriptor.bin"))
        // Inter-node RaftService RPCs travel zstd-compressed on the wire via the
        // shared pure-Rust transport codec (no C FFI). Both generated client and
        // server use it, so the framing stays symmetric.
        .codec_path("coordinode_wire::ZstdCodec")
        .compile_protos(&[raft_proto], std::slice::from_ref(&proto_root_str))?;

    // The version handshake keeps tonic's plain protobuf codec: the transport
    // codec above may change between releases, the handshake never does.
    let handshake_proto = format!("{proto_root_str}/coordinode/internode/handshake.proto");
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .file_descriptor_set_path(out_dir.join("handshake.descriptor.bin"))
        .compile_protos(&[handshake_proto], std::slice::from_ref(&proto_root_str))?;

    // Commands routed between members carry row batches: the transport codec
    // compresses them like the consensus traffic.
    let routing_proto = format!("{proto_root_str}/coordinode/internode/routing/routing.proto");
    // A statement is far larger than the credits and cancels that share its
    // message on a session: boxed, it does not size every one of them.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .file_descriptor_set_path(out_dir.join("routing.descriptor.bin"))
        .boxed(".coordinode.internode.routing.RoutedRequest.request.execute")
        .codec_path("coordinode_wire::ZstdCodec")
        .compile_protos(&[routing_proto], &[proto_root_str])?;

    Ok(())
}
