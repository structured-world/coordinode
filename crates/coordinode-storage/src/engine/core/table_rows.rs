//! The rows a committed unit writes into `STORAGE COLUMNAR` tables.
//!
//! A table's rows live in a tree of its own, outside every partition, and are
//! part of the unit like any other effect: decided with it, journalled or
//! replicated in it, and applied here at its commit timestamp. The rows of one
//! table land as one lsm batch.
//!
//! The table's tree holds the coverage marker of the entry, of the store's own
//! journal or of its group's log, in the rows' batch, as a partition's tree
//! does: a replay writes the table exactly what it lacks, and the log keeps
//! the entry until the table has it on disk. A store with neither log keeps no
//! such record: its rows are flushed before the partitions take the unit, so
//! a crash never leaves the unit's other effects without them.

use coordinode_core::namespace::NamespaceId;
use coordinode_core::schema::definition::{
    LABEL_CURRENT_REVISION_KEY_PREFIX, LABEL_SCHEMA_KEY_PREFIX,
};
use coordinode_core::schema::label_id::LabelId;

use super::{Deployment, StorageEngine};
use crate::columnar::{Declared, table_of_tree, tree_id};
use crate::engine::claims::evaluate::current_binding;
use crate::engine::coverage::{Domain, Mark};
use crate::engine::partition::Partition;
use crate::engine::table_trees::{declared_table, declared_table_with};
use crate::engine::transaction::WriteBuffer;
use crate::error::{StorageError, StorageResult};

/// The rows of one table, borrowed from the unit.
struct Group<'m> {
    namespace: NamespaceId,
    /// The id of the table's tree.
    tree: &'m str,
    /// The identity the table is declared under.
    label: LabelId,
    rows: Vec<(&'m [u8], &'m [u8])>,
}

/// What a unit writes to one namespace's catalog about its labels.
struct CatalogWrites {
    namespace: NamespaceId,
    /// The bindings and definitions, as they will stand.
    staged: WriteBuffer,
    /// The names bound among them.
    bound: Vec<String>,
}

/// A table whose tree was made for a declaration that has yet to land.
pub(super) struct DeclaredTable {
    engine: StorageEngine,
    tree: String,
    stamp: u64,
}

/// A unit's rows, by table, and what it declares of the tables.
#[derive(Default)]
pub(super) struct TableRows<'m> {
    /// The namespace the rows pushed next belong to.
    namespace: Option<NamespaceId>,
    groups: Vec<Group<'m>>,
    catalogs: Vec<CatalogWrites>,
}

impl<'m> TableRows<'m> {
    /// The rows that follow are of `namespace`.
    pub(super) fn write_to(&mut self, namespace: NamespaceId) {
        self.namespace = Some(namespace);
    }

    /// Take a row of the table declared as `label`, whose tree is `tree`. The
    /// unit named its namespace before it.
    pub(super) fn push(
        &mut self,
        (tree, label): (&'m str, LabelId),
        key: &'m [u8],
        value: &'m [u8],
    ) {
        let Some(namespace) = self.namespace else {
            debug_assert!(false, "a row named no namespace");
            return;
        };
        let of_table =
            |g: &Group<'_>| g.namespace == namespace && g.tree == tree && g.label == label;
        // A unit's rows of one table follow each other.
        let at = match self.groups.iter().rposition(of_table) {
            Some(at) => at,
            None => {
                self.groups.push(Group {
                    namespace,
                    tree,
                    label,
                    rows: Vec::new(),
                });
                self.groups.len() - 1
            }
        };
        self.groups[at].rows.push((key, value));
    }

    /// Take the unit's write of `value` at `key` of the namespace's Schema
    /// tree, of which a label's binding and definition tell what a table is
    /// once the unit has landed.
    pub(super) fn catalog_write(&mut self, key: &[u8], value: &[u8]) {
        let name = key.strip_prefix(LABEL_CURRENT_REVISION_KEY_PREFIX);
        if name.is_none() && !key.starts_with(LABEL_SCHEMA_KEY_PREFIX) {
            return;
        }
        let Some(namespace) = self.namespace else {
            debug_assert!(false, "a catalog write named no namespace");
            return;
        };
        let at = match self.catalogs.iter().position(|c| c.namespace == namespace) {
            Some(at) => at,
            None => {
                self.catalogs.push(CatalogWrites {
                    namespace,
                    staged: WriteBuffer::new(),
                    bound: Vec::new(),
                });
                self.catalogs.len() - 1
            }
        };
        let catalog = &mut self.catalogs[at];
        // A key that is no name is not a binding the catalog reads by name.
        if let Some(name) = name.and_then(|name| std::str::from_utf8(name).ok()) {
            catalog.bound.push(name.to_owned());
        }
        catalog
            .staged
            .insert((Partition::Schema, key.to_vec()), Some(value.to_vec()));
    }

    /// Write the rows at `seqno`, the unit's commit timestamp, under `cover`,
    /// and make the trees of the tables the unit declares, where the log of a
    /// group brings them: each is [`DeclaredTable::landed`] once the unit's
    /// other writes are in.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read, a tree cannot be made, or one refuses its
    /// rows.
    pub(super) fn apply(
        &self,
        deployment: &Deployment,
        seqno: lsm_tree::SeqNo,
        cover: Option<Mark>,
    ) -> StorageResult<Vec<DeclaredTable>> {
        let mut declared = Vec::new();
        if cover.is_some_and(|mark| mark.domain == Domain::Raft) {
            for catalog in &self.catalogs {
                catalog.make_trees(deployment, &mut declared)?;
            }
        }
        for group in &self.groups {
            let catalog = self
                .catalogs
                .iter()
                .find(|catalog| catalog.namespace == group.namespace)
                .map(|catalog| &catalog.staged);
            group.apply(deployment, catalog, seqno, cover)?;
        }
        Ok(declared)
    }
}

impl CatalogWrites {
    /// Make the tree of every table these writes declare, empty tables among
    /// them, before the declaration lands: a catalog that has a table on
    /// disk has its tree there. The tree of the table it takes the name of is
    /// not touched, and is no longer read.
    fn make_trees(
        &self,
        deployment: &Deployment,
        declared: &mut Vec<DeclaredTable>,
    ) -> StorageResult<()> {
        if self.bound.is_empty() {
            return Ok(());
        }
        let engine = deployment.engine(self.namespace)?;
        for name in &self.bound {
            let table = declared_table_with(&engine, name, &self.staged)?;
            let Declared::Table(label) = table else {
                continue;
            };
            // Another revision of a table that is there.
            if declared_table(&engine, name)? == table {
                continue;
            }
            let tree = tree_id(name, label);
            let stamp = engine.provide_table(&tree)?;
            declared.push(DeclaredTable {
                engine: engine.clone(),
                tree,
                stamp,
            });
        }
        Ok(())
    }
}

impl DeclaredTable {
    /// The declaration has landed.
    ///
    /// # Errors
    ///
    /// The namespace is closed.
    pub(super) fn landed(self) -> StorageResult<()> {
        self.engine.table_declared(&self.tree, self.stamp)
    }
}

impl Group<'_> {
    fn apply(
        &self,
        deployment: &Deployment,
        catalog: Option<&WriteBuffer>,
        seqno: lsm_tree::SeqNo,
        cover: Option<Mark>,
    ) -> StorageResult<()> {
        let engine = deployment.engine(self.namespace)?;
        // The member-local journal carries no table's rows.
        let mark = cover.filter(|mark| mark.domain != Domain::Local);
        let own_journal = mark.is_some_and(|mark| mark.domain == Domain::Journal);
        let table = table_of_tree(self.tree);
        // Its writer found the tree and holds the set of them. A member
        // applying the entry of another, or applying one again, may have a
        // catalog already past the table.
        if !own_journal {
            let none = WriteBuffer::new();
            let declared = current_binding(&engine, table, catalog.unwrap_or(&none))?
                .and_then(|binding| binding.live_id());
            if declared != Some(self.label) {
                tracing::debug!(
                    %table,
                    "rows of a table no longer declared are left out"
                );
                return Ok(());
            }
        }
        // Made with the declaration: one made here in its place would hide
        // that the table's earlier rows are gone.
        let tree = engine.columnar_table_tree(self.tree).ok_or_else(|| {
            StorageError::TableTreeMissing {
                table: table.to_owned(),
            }
        })?;

        let (added, memtable) =
            super::apply_columnar_rows(&tree, self.rows.iter().copied(), seqno, mark)?;
        // A table's tree lands where the node partition's does.
        deployment
            .coordinator
            .flush_trigger()
            .wrote(&tree, Partition::Node, added, memtable);
        match (mark, &deployment.coverage) {
            (Some(mark), Some(coverage)) if own_journal => {
                coverage.note_table_marker(self.namespace, self.tree, mark.index);
            }
            // A fold reads the group log's markers from the table itself.
            (Some(_), _) => {}
            (None, _) => engine.flush_memtables(&tree)?,
        }
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = deployment.on_columnar_row.lock().as_mut() {
            hook();
        }
        Ok(())
    }
}
