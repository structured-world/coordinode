mod authority;
pub mod closure;
pub mod cluster;
pub mod engine_hold;
#[cfg(test)]
#[allow(clippy::expect_used)]
mod limited_store;
mod log_room;
mod log_sync;
pub mod member;
pub mod proposal;
pub mod read_fence;
pub mod snapshot;
pub mod storage;
pub mod wait_majority;

/// The unit tests' allocator: the system one, with allocations attributed to
/// groups so a test counts what a piece of work held at once
/// (`coordinode_test_fixtures::alloc_peak`).
#[cfg(test)]
#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// Generated protobuf types for Raft inter-node gRPC protocol.
pub mod proto {
    pub mod replication {
        tonic::include_proto!("coordinode.v1.replication");
    }
    /// The frozen version handshake between members.
    pub mod internode {
        tonic::include_proto!("coordinode.internode");

        /// Whole commands routed from the member a client reached to the
        /// member that executes them.
        pub mod routing {
            tonic::include_proto!("coordinode.internode.routing");
        }
    }

    /// Encoded descriptor set of the consensus service.
    pub const RAFT_DESCRIPTOR_SET: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/raft.descriptor.bin"));
    /// Encoded descriptor set of the version handshake service.
    pub const HANDSHAKE_DESCRIPTOR_SET: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/handshake.descriptor.bin"));
    /// Encoded descriptor set of the command routing service.
    pub const ROUTING_DESCRIPTOR_SET: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/routing.descriptor.bin"));
}
