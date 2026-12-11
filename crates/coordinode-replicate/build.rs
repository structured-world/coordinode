/// Resolve a path to an absolute form that protoc can consume on all platforms.
///
/// `std::path::Path::canonicalize()` on Windows returns a UNC extended-length
/// path with a `\\?\` prefix (e.g. `\\?\D:\a\...`). protoc does not understand
/// this prefix and fails with "Invalid file name pattern". Strip it so protoc
/// receives a plain absolute Windows path (`D:\a\...`).
#[cfg(feature = "transfer")]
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
    compile_transfer_protos()
}

#[cfg(feature = "transfer")]
fn compile_transfer_protos() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")?;
    // Proto files live in the `proto/` submodule at the workspace root.
    // From this crate (crates/coordinode-replicate/) that's ../../proto.
    let proto_root =
        canonicalize_for_protoc(&std::path::Path::new(&manifest_dir).join("../../proto"));

    let proto_root_str = proto_root.display().to_string();

    // Regenerate whenever any `.proto` under the submodule changes: the proto
    // tree lives outside the crate, so without this cargo never re-runs
    // build.rs after the submodule moves and the bindings silently go stale.
    println!("cargo:rerun-if-changed={proto_root_str}/coordinode");

    let transfer_proto = format!("{proto_root_str}/coordinode/v1/replication/transfer.proto");

    // Both stubs: a node is a target (server) for inbound transfers and a source
    // (client) for outbound ones.
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        // SegmentTransferService payloads travel zstd-compressed on the wire via
        // the shared pure-Rust transport codec. This build compiles only
        // transfer.proto, so the codec scopes to SegmentTransferService and never
        // touches the client-facing CDC ChangeStreamService (built elsewhere).
        .codec_path("coordinode_wire::ZstdCodec")
        // The server names the methods it routes from this set.
        .file_descriptor_set_path(
            std::path::PathBuf::from(std::env::var("OUT_DIR")?).join("transfer.descriptor.bin"),
        )
        .compile_protos(&[transfer_proto], &[proto_root_str])?;

    Ok(())
}

/// Only segment transfer has generated stubs: without it there is nothing to
/// compile and no protoc is needed.
#[cfg(not(feature = "transfer"))]
fn compile_transfer_protos() -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}
