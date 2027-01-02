// The query layer reaches storage only through Layer-4 modality stores. Naming the physical storage partition enum here leaks a Layer-3
// concern upward; the only allowances are the partition-parameterised
// transaction primitives (which take a partition by argument) and test
// fixtures that plant raw state. See clippy.toml for the disallowed type.
#![deny(clippy::disallowed_types)]

pub mod advisor;
pub use coordinode_cypher::cypher;
pub mod executor;
pub mod frontend;
pub use coordinode_cypher::function;
pub mod graphql;
pub mod index;
pub mod plan;
pub mod planner;
pub mod procedure;
pub mod sql;
