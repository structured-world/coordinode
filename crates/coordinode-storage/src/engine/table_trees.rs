//! The `STORAGE COLUMNAR` table trees one transaction creates and drops,
//! made to follow its outcome.
//!
//! A tree is no part of a commit: it is a directory of its own. A table's
//! creation needs its tree before the commit, for the rows the transaction
//! writes, so a transaction that does not commit removes the trees it made.
//! A drop removes nothing until the commit is decided: a refused one, or a
//! rollback, leaves the table with every row. A transaction that drops a
//! table and creates another of the name has both trees until then, the new
//! one under an id of its own ([`tree_id`]); others read the one the catalog
//! declares. Trees are told apart by the stamp of their creation, so nothing
//! here reaches a table made under the name by another transaction.
//!
//! A commit whose outcome is not known leaves both kinds of tree in place,
//! as does a crash between a commit and the removal. What was left goes with
//! the next drop of a table of the name, whose commit comes after whatever
//! decided it, or with the next creation of one
//! ([`ColumnarTableRegistry::create_undecided`]); a store outside a group
//! removes it when it opens ([`StorageEngine::remove_left_tables`]).
//!
//! [`ColumnarTableRegistry::create_undecided`]: crate::columnar::ColumnarTableRegistry::create_undecided

use std::sync::Weak;

use coordinode_core::schema::label_id::LabelId;

use crate::columnar::{ColumnarTableRegistry, Declared, tree_id};
use crate::engine::claims::evaluate::{current_binding, label_body};
use crate::engine::core::StorageEngine;
use crate::engine::transaction::WriteBuffer;
use crate::engine::tree_set::TreeSetHold;
use crate::error::{StorageError, StorageResult};

/// The identity a table or type `name` is declared under in the catalog as
/// committed now.
pub(crate) fn declared_label(engine: &StorageEngine, name: &str) -> StorageResult<Option<LabelId>> {
    Ok(current_binding(engine, name, &WriteBuffer::new())?
        .filter(|binding| binding.declared_revision() != 0)
        .map(|binding| binding.id))
}

/// The identity `name` has in the catalog as committed now.
pub(crate) fn live_label(engine: &StorageEngine, name: &str) -> StorageResult<Option<LabelId>> {
    Ok(current_binding(engine, name, &WriteBuffer::new())?.and_then(|binding| binding.live_id()))
}

/// What the catalog as committed now holds under the table name `name`. A
/// definition whose body is missing tells nothing of it.
pub(crate) fn declared_table(engine: &StorageEngine, name: &str) -> StorageResult<Declared> {
    let Some(binding) = current_binding(engine, name, &WriteBuffer::new())? else {
        return Ok(Declared::Unbound);
    };
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(Declared::NoTable);
    }
    Ok(
        match label_body(engine, name, revision, &WriteBuffer::new())? {
            Some(schema) if schema.is_columnar() => Declared::Table(binding.id),
            Some(_) => Declared::NoTable,
            None => Declared::Unbound,
        },
    )
}

/// Every table the catalog in `schema`, a namespace's Schema tree, declares
/// now, by name, with its identity. Read from the tree alone, for a store
/// that is not open. A definition whose body is missing tells nothing of it.
///
/// # Errors
///
/// The tree cannot be read, or a record does not decode.
pub(crate) fn declared_tables_in(
    schema: &lsm_tree::AnyTree,
) -> StorageResult<Vec<(String, LabelId)>> {
    use coordinode_core::schema::definition::LABEL_CURRENT_REVISION_KEY_PREFIX;
    use lsm_tree::{AbstractTree as _, Guard as _};

    let mut tables = Vec::new();
    for guard in schema.prefix(
        LABEL_CURRENT_REVISION_KEY_PREFIX,
        lsm_tree::SeqNo::MAX,
        None,
    ) {
        let (key, value) = guard.into_inner()?;
        if let Some(label) = table_bound_by(schema, &key, &value)? {
            let name = std::str::from_utf8(&key[LABEL_CURRENT_REVISION_KEY_PREFIX.len()..])
                .map_err(|e| undecodable(&key, &e))?;
            tables.push((name.to_owned(), label));
        }
    }
    Ok(tables)
}

/// The identity of the table the catalog in `schema`, a namespace's Schema
/// tree, declares now under `name`; `None` when it declares none. As
/// [`declared_tables_in`].
///
/// # Errors
///
/// As [`declared_tables_in`].
pub(crate) fn declared_table_in(
    schema: &lsm_tree::AnyTree,
    name: &str,
) -> StorageResult<Option<LabelId>> {
    use lsm_tree::AbstractTree as _;

    let key = coordinode_core::schema::definition::encode_label_current_revision_key(name);
    match schema.get(&key, lsm_tree::SeqNo::MAX)? {
        Some(value) => table_bound_by(schema, &key, &value),
        None => Ok(None),
    }
}

/// The identity of the table the name binding `value`, stored at `key` of
/// `schema`, declares; `None` when what it declares is no `STORAGE COLUMNAR`
/// table, or its definition has no body.
fn table_bound_by(
    schema: &lsm_tree::AnyTree,
    key: &[u8],
    value: &[u8],
) -> StorageResult<Option<LabelId>> {
    use coordinode_core::schema::definition::{LabelSchema, encode_label_schema_key};
    use coordinode_core::schema::label_id::LabelBinding;
    use lsm_tree::AbstractTree as _;

    let payload = crate::engine::revision::payload_of;
    let binding = LabelBinding::decode(payload(value)?)
        .ok_or_else(|| undecodable(key, &"not a name binding"))?;
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(None);
    }
    let definition = encode_label_schema_key(binding.id, revision);
    let Some(body) = schema.get(&definition, lsm_tree::SeqNo::MAX)? else {
        return Ok(None);
    };
    let declared =
        LabelSchema::from_msgpack(payload(&body)?).map_err(|e| undecodable(&definition, &e))?;
    Ok(declared.is_columnar().then_some(binding.id))
}

fn undecodable(key: &[u8], why: &dyn std::fmt::Display) -> StorageError {
    StorageError::Serialization(format!(
        "the schema record {}: {why}",
        String::from_utf8_lossy(key)
    ))
}

/// A tree a transaction created, for `table` as it declares it.
struct Created {
    table: String,
    tree: String,
    stamp: u64,
    label: LabelId,
}

/// A table a transaction drops: its tree is removed once `label` is retired.
struct Dropped {
    table: String,
    tree: String,
    stamp: u64,
    label: LabelId,
}

/// See the [module docs](self). Undoes what it holds when it drops
/// undecided.
#[derive(Default)]
pub(crate) struct TableTrees {
    /// Held from the first change of a tree until the last is settled or
    /// undone, so a capture sees the trees and the catalog agree.
    hold: Option<TreeSetHold>,
    registry: Weak<ColumnarTableRegistry>,
    created: Vec<Created>,
    dropped: Vec<Dropped>,
    /// The commit was handed over: what it created is no longer this
    /// transaction's to remove.
    settled: bool,
}

impl TableTrees {
    /// The hold on the set of trees, taken with the first call.
    pub(crate) fn hold(&mut self, engine: &StorageEngine) -> &TreeSetHold {
        self.hold.get_or_insert_with(|| engine.hold_tree_set())
    }

    /// Neither creates nor drops a table.
    pub(crate) fn is_empty(&self) -> bool {
        self.created.is_empty() && self.dropped.is_empty()
    }

    fn own(&self, table: &str) -> Option<&Created> {
        self.created.iter().find(|created| created.table == table)
    }

    /// The stamp of the tree the transaction created for `table`.
    pub(crate) fn created_here(&self, table: &str) -> Option<u64> {
        self.own(table).map(|created| created.stamp)
    }

    /// The stamp of the tree the transaction created for `table` declared as
    /// `label`, while nobody else can reach it: until the commit is handed
    /// over every row in it is this transaction's.
    pub(crate) fn private(&self, table: &str, label: LabelId) -> Option<u64> {
        if self.settled {
            return None;
        }
        self.own(table)
            .filter(|created| created.label == label)
            .map(|created| created.stamp)
    }

    /// Create the tree of `table`, the transaction's own until it commits.
    /// `staged` holds the transaction's declaration of it.
    pub(crate) fn create(
        &mut self,
        engine: &StorageEngine,
        table: &str,
        staged: &WriteBuffer,
    ) -> StorageResult<()> {
        self.hold(engine);
        self.registry = engine.table_registry()?;
        let label = current_binding(engine, table, staged)?
            .and_then(|binding| binding.live_id())
            .ok_or_else(|| StorageError::InvalidConfig(format!("table {table} is not declared")))?;
        let replaces = self
            .dropped
            .iter()
            .find(|dropped| dropped.table == table)
            .map(|dropped| (dropped.tree.as_str(), dropped.label));
        let tree = tree_id(table, label, replaces.is_some());
        let stamp = engine.create_undecided_table(&tree, replaces)?;
        self.created.push(Created {
            table: table.to_owned(),
            tree,
            stamp,
            label,
        });
        self.settled = false;
        Ok(())
    }

    /// Drop the tree of `table`: at once when the transaction created it, a
    /// tree nobody else has; otherwise when the commit is decided. `staged`
    /// holds the transaction's drop of it, which names the identity the table
    /// has in the transaction's view, whatever the name is bound to since.
    pub(crate) fn drop_table(
        &mut self,
        engine: &StorageEngine,
        table: &str,
        staged: &WriteBuffer,
    ) -> StorageResult<()> {
        self.hold(engine);
        let registry = engine.table_registry()?;
        self.registry = registry.clone();
        let Some(registry) = registry.upgrade() else {
            return Ok(());
        };
        if let Some(own) = self.created.iter().position(|own| own.table == table) {
            registry.drop_stamped(&self.created[own].tree, self.created[own].stamp)?;
            self.created.swap_remove(own);
            return Ok(());
        }
        let Some(label) = current_binding(engine, table, staged)?.map(|binding| binding.id) else {
            return Ok(());
        };
        let tree = registry.id_of(table, label);
        if let Some(stamp) = registry.stamp(&tree) {
            self.dropped.push(Dropped {
                table: table.to_owned(),
                tree: tree.into_owned(),
                stamp,
                label,
            });
        }
        Ok(())
    }

    /// The commit was handed over, and applied or may yet: leave each
    /// created tree to the table the catalog now declares, and remove each
    /// dropped one whose table it no longer does. What the catalog does not
    /// show yet stays as it is.
    ///
    /// The commit stands whatever happens here: a tree that cannot be
    /// removed is left for the next creation under its name.
    pub(crate) fn settle(&mut self, engine: &StorageEngine) {
        self.settled = true;
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        for created in &self.created {
            let table = &created.table;
            match live_label(engine, table) {
                Ok(live) if live == Some(created.label) => {
                    registry.decide(&created.tree, created.stamp);
                }
                Ok(_) => {}
                Err(error) => {
                    tracing::warn!(%table, %error, "a created table is not confirmed");
                }
            }
        }
        // One commit retired them all, so one sync covers every tree.
        let mut synced = false;
        for dropped in std::mem::take(&mut self.dropped) {
            let table = &dropped.table;
            // Taken before the catalog is read: a tree decided by now is of a
            // table that read shows, or of none.
            let others = registry.decided(table);
            let removed = live_label(engine, table).and_then(|live| {
                if live == Some(dropped.label) {
                    return Ok(());
                }
                // The rows go only once a crash cannot take the drop back.
                if !synced {
                    engine.sync_applied()?;
                    synced = true;
                }
                registry.drop_stamped(&dropped.tree, dropped.stamp)?;
                engine.table_dropped();
                // An earlier replacement of the table had committed or been
                // refused before this drop could commit, so what it left when
                // cut short is nobody's.
                if declared_table(engine, table)? == Declared::NoTable {
                    for (tree, stamp) in others {
                        registry.drop_stamped(&tree, stamp)?;
                    }
                }
                Ok(())
            });
            if let Err(error) = removed {
                tracing::warn!(%table, %error, "the tree of a dropped table is left behind");
            }
        }
    }

    /// Nothing of the transaction applies: remove the trees it created and
    /// keep the ones it would have dropped.
    pub(crate) fn undo(&mut self) {
        self.dropped.clear();
        let created = std::mem::take(&mut self.created);
        if self.settled || created.is_empty() {
            return;
        }
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        for Created {
            table, tree, stamp, ..
        } in created
        {
            if let Err(error) = registry.drop_stamped(&tree, stamp) {
                tracing::warn!(%table, %error, "the tree of a table not created is left behind");
            }
        }
    }
}

impl Drop for TableTrees {
    fn drop(&mut self) {
        self.undo();
    }
}
