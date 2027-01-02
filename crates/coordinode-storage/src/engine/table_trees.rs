//! The `STORAGE COLUMNAR` table trees one transaction creates and drops,
//! made to follow its outcome, and the rows it writes into such tables.
//!
//! Rows are staged here and commit in the transaction's unit beside its other
//! writes ([`Mutation::TableRow`]): nothing of them is in a tree before the
//! commit is decided, and the transaction reads them back from here.
//!
//! A tree is no part of a commit: it is a directory of its own. A table's
//! creation needs its tree before the commit, for the rows the unit carries,
//! so a transaction that does not commit removes the trees it made.
//! A drop removes nothing until the commit is decided: a refused one, or a
//! rollback, leaves the table with every row. A transaction that drops a
//! table and creates another of the name has both trees until then; others
//! read the one the catalog declares. A tree's id names the declaration it is
//! of ([`tree_id`]), and its stamp the creation, so nothing here reaches a
//! table made under the name by another transaction.
//!
//! A commit whose outcome is not known leaves both kinds of tree in place,
//! as does a crash between a commit and the removal. What was left goes with
//! the next drop of a table of the name, whose commit comes after whatever
//! decided it, or with the next creation of one
//! ([`ColumnarTableRegistry::create_undecided`]); a store outside a group
//! removes it when it opens ([`StorageEngine::remove_left_tables`]).
//!
//! Every member of a group makes a table's tree as it applies the declaration,
//! and removes the tree of a dropped one before it lets the log's entries go.
//!
//! [`ColumnarTableRegistry::create_undecided`]: crate::columnar::ColumnarTableRegistry::create_undecided

use std::collections::BTreeMap;
use std::sync::Weak;

use coordinode_core::graph::intern::DictionaryError;
use coordinode_core::schema::definition::{LabelSchema, encode_label_schema_key};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::proposal::Mutation;

use crate::columnar::{ColumnarTableRegistry, Declared, tree_id};
use crate::engine::claims::evaluate::{current_binding, staged_schema_read};
use crate::engine::core::{StorageEngine, WritePressure};
use crate::engine::scope::{MAX_TABLE_FILE_NAME, table_file_name};
use crate::engine::transaction::WriteBuffer;
use crate::engine::transaction::tree_room::TreeRoom;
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
    declared_table_with(engine, name, &WriteBuffer::new())
}

/// [`declared_table`] once the catalog writes `staged` holds have landed.
pub(crate) fn declared_table_with(
    engine: &StorageEngine,
    name: &str,
    staged: &WriteBuffer,
) -> StorageResult<Declared> {
    let Some(binding) = current_binding(engine, name, staged)? else {
        return Ok(Declared::Unbound);
    };
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(Declared::NoTable);
    }
    let key = encode_label_schema_key(binding.id, revision);
    let Some(body) = staged_schema_read(engine, staged, key)? else {
        return Ok(Declared::Unbound);
    };
    let rows = LabelSchema::row_facts_from_msgpack(&body)
        .map_err(|e| StorageError::Serialization(format!("label schema '{name}': {e}")))?;
    Ok(if rows.columnar {
        Declared::Table(binding.id)
    } else {
        Declared::NoTable
    })
}

/// The first table the catalog in `schema`, a namespace's Schema tree,
/// declares now whose tree, by its id, is not there as `has_tree` tells. Read
/// from the tree alone, for a store that is not open, and one declaration at a
/// time: a catalog of any size is held in no memory. A definition whose body
/// is missing tells nothing of it.
///
/// # Errors
///
/// The tree cannot be read, or a record does not decode.
pub(crate) fn first_table_without_tree(
    schema: &lsm_tree::AnyTree,
    mut has_tree: impl FnMut(String) -> bool,
) -> StorageResult<Option<(String, LabelId)>> {
    use coordinode_core::schema::definition::LABEL_CURRENT_REVISION_KEY_PREFIX;
    use lsm_tree::{AbstractTree as _, Guard as _};

    for guard in schema.prefix(
        LABEL_CURRENT_REVISION_KEY_PREFIX,
        lsm_tree::SeqNo::MAX,
        None,
    ) {
        let (key, value) = guard.into_inner()?;
        if let Declared::Table(label) = bound_by(schema, &key, &value, lsm_tree::SeqNo::MAX)? {
            let name = std::str::from_utf8(&key[LABEL_CURRENT_REVISION_KEY_PREFIX.len()..])
                .map_err(|e| undecodable(&key, &e))?;
            if !has_tree(tree_id(name, label)) {
                return Ok(Some((name.to_owned(), label)));
            }
        }
    }
    Ok(None)
}

/// The identity of the table the catalog in `schema`, a namespace's Schema
/// tree, declares now under `name`; `None` when it declares none. As
/// [`first_table_without_tree`].
///
/// # Errors
///
/// As [`first_table_without_tree`].
pub(crate) fn declared_table_in(
    schema: &lsm_tree::AnyTree,
    name: &str,
) -> StorageResult<Option<LabelId>> {
    Ok(
        match declared_table_at(schema, name, lsm_tree::SeqNo::MAX)? {
            Declared::Table(label) => Some(label),
            Declared::NoTable | Declared::Unbound => None,
        },
    )
}

/// What the catalog in `schema`, a namespace's Schema tree, holds under the
/// table name `name` at `snapshot`. A definition whose body is missing tells
/// nothing of it.
///
/// # Errors
///
/// As [`first_table_without_tree`].
pub(crate) fn declared_table_at(
    schema: &lsm_tree::AnyTree,
    name: &str,
    snapshot: lsm_tree::SeqNo,
) -> StorageResult<Declared> {
    use lsm_tree::AbstractTree as _;

    let key = coordinode_core::schema::definition::encode_label_current_revision_key(name);
    match schema.get(&key, snapshot)? {
        Some(value) => bound_by(schema, &key, &value, snapshot),
        None => Ok(Declared::Unbound),
    }
}

/// What the name binding `value`, stored at `key` of `schema`, declares at
/// `snapshot`.
fn bound_by(
    schema: &lsm_tree::AnyTree,
    key: &[u8],
    value: &[u8],
    snapshot: lsm_tree::SeqNo,
) -> StorageResult<Declared> {
    use coordinode_core::schema::label_id::LabelBinding;
    use lsm_tree::AbstractTree as _;

    let payload = crate::engine::revision::payload_of;
    let binding = LabelBinding::decode(payload(value)?)
        .ok_or_else(|| undecodable(key, &"not a name binding"))?;
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(Declared::NoTable);
    }
    let definition = encode_label_schema_key(binding.id, revision);
    let Some(body) = schema.get(&definition, snapshot)? else {
        return Ok(Declared::Unbound);
    };
    let rows = LabelSchema::row_facts_from_msgpack(payload(&body)?)
        .map_err(|e| undecodable(&definition, &e))?;
    Ok(if rows.columnar {
        Declared::Table(binding.id)
    } else {
        Declared::NoTable
    })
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

/// The rows a transaction writes into the table declared as `label`.
pub(crate) struct StagedRows {
    table: String,
    label: LabelId,
    tree: String,
    rows: BTreeMap<Vec<u8>, Vec<u8>>,
    /// What the running statement paid for the nodes of `rows`.
    room: TreeRoom,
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
    /// The rows the transaction writes, by table, until its commit takes
    /// them into its unit.
    staged: Vec<StagedRows>,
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

    /// Another statement pays for the rows staged from now on.
    pub(crate) fn pay_rows_anew(&mut self) {
        for staged in &mut self.staged {
            staged.room = TreeRoom::found::<Vec<u8>, Vec<u8>>(staged.rows.len());
        }
    }

    /// Bytes to pay before a row of `table` declared as `label` is staged
    /// under `key`, beside the key and its value.
    pub(crate) fn row_growth(&self, (table, label): (&str, LabelId), key: &[u8]) -> usize {
        let staged = self
            .staged
            .iter()
            .find(|staged| staged.label == label && staged.table == table);
        let Some(staged) = staged else {
            return TreeRoom::default().growth::<Vec<u8>, Vec<u8>>(0);
        };
        let growth = staged.room.growth::<Vec<u8>, Vec<u8>>(staged.rows.len());
        // The rows are searched only when one more would need them.
        if growth > 0 && staged.rows.contains_key(key) {
            0
        } else {
            growth
        }
    }

    /// Stage a row of `table`, declared as `label` in the transaction's
    /// view, which reads at `read_at`, the [`Self::row_growth`] of it paid.
    /// The rows of a table all go into the tree its first one found. Returns
    /// the value staged under `key` before.
    ///
    /// # Errors
    ///
    /// As [`Self::check_tree`]; nothing is staged.
    pub(crate) fn stage_row(
        &mut self,
        engine: &StorageEngine,
        read_at: u64,
        (table, label): (&str, LabelId),
        (key, value): (Vec<u8>, Vec<u8>),
        growth: usize,
    ) -> StorageResult<Option<Vec<u8>>> {
        let at = match self
            .staged
            .iter()
            .position(|staged| staged.label == label && staged.table == table)
        {
            Some(at) => at,
            None => {
                self.hold(engine);
                let tree = tree_id(table, label);
                self.check_tree(engine, read_at, table, &tree)?;
                self.staged.push(StagedRows {
                    table: table.to_owned(),
                    label,
                    tree,
                    rows: BTreeMap::new(),
                    room: TreeRoom::default(),
                });
                self.staged.len() - 1
            }
        };
        let staged = &mut self.staged[at];
        let replaced = staged.rows.insert(key, value);
        if replaced.is_none() {
            staged.room.add(growth);
        }
        Ok(replaced)
    }

    /// Refuse a row of `table` whose tree `tree` is not the one the
    /// transaction read the table with: rows go into the tree the table's
    /// creation made, never into one standing in for it.
    ///
    /// # Errors
    ///
    /// [`StorageError::TableTreeMissing`] when there is no such tree;
    /// [`StorageError::TableCreatedSinceRead`] when it is newer than
    /// `read_at` and another transaction made it.
    fn check_tree(
        &self,
        engine: &StorageEngine,
        read_at: u64,
        table: &str,
        tree: &str,
    ) -> StorageResult<()> {
        let stamp = engine
            .table_registry()?
            .upgrade()
            .and_then(|registry| registry.stamp(tree))
            .ok_or_else(|| StorageError::TableTreeMissing {
                table: table.to_owned(),
            })?;
        if stamp > read_at && self.own(table).map(|own| own.stamp) != Some(stamp) {
            return Err(StorageError::TableCreatedSinceRead {
                table: table.to_owned(),
            });
        }
        Ok(())
    }

    /// [`Self::check_tree`] for every table with staged rows, before the
    /// commit hands them over.
    pub(crate) fn check_staged(&self, engine: &StorageEngine, read_at: u64) -> StorageResult<()> {
        self.staged
            .iter()
            .try_for_each(|staged| self.check_tree(engine, read_at, &staged.table, &staged.tree))
    }

    /// Whether any row is staged.
    pub(crate) fn has_rows(&self) -> bool {
        !self.staged.is_empty()
    }

    /// The bytes of the staged rows, keys and values.
    pub(crate) fn staged_bytes(&self) -> usize {
        self.staged
            .iter()
            .flat_map(|staged| &staged.rows)
            .map(|(key, value)| key.len() + value.len())
            .sum()
    }

    /// The worst verdict the staged rows meet in their tables.
    pub(crate) fn pressure(&self, engine: &StorageEngine) -> WritePressure {
        self.staged
            .iter()
            .map(|staged| engine.columnar_write_pressure(&staged.tree))
            .fold(WritePressure::None, WritePressure::worse)
    }

    /// The staged rows of `table` declared as `label`, in key order.
    pub(crate) fn rows_of(
        &self,
        table: &str,
        label: LabelId,
    ) -> impl Iterator<Item = (&[u8], &[u8])> {
        self.staged
            .iter()
            .filter(move |staged| staged.label == label && staged.table == table)
            .flat_map(|staged| &staged.rows)
            .map(|(key, value)| (key.as_slice(), value.as_slice()))
    }

    /// Take the staged rows as the unit's operations, by table and in key
    /// order.
    pub(crate) fn take_rows(&mut self) -> impl Iterator<Item = Mutation> + use<> {
        std::mem::take(&mut self.staged).into_iter().flat_map(
            |StagedRows {
                 label, tree, rows, ..
             }| {
                rows.into_iter()
                    .map(move |(key, value)| Mutation::TableRow {
                        tree: tree.clone(),
                        label,
                        key,
                        value,
                    })
            },
        )
    }

    /// Write the staged rows at once, each table's durable when it is done:
    /// how a transaction without a clock, which commits no unit, ends.
    ///
    /// # Errors
    ///
    /// A tree refuses its rows.
    pub(crate) fn write_rows(&mut self, engine: &StorageEngine) -> StorageResult<()> {
        for StagedRows { tree, rows, .. } in std::mem::take(&mut self.staged) {
            let held = self.hold(engine);
            for (key, value) in rows {
                engine.columnar_insert_held(held, &tree, key, value, engine.next_seqno())?;
            }
            engine.finish_columnar_statement(&tree)?;
        }
        Ok(())
    }

    /// Create the tree of `table`, the transaction's own until it commits.
    /// `staged` holds the transaction's declaration of it.
    ///
    /// # Errors
    ///
    /// [`StorageError::FieldDictionary`] for a name no file can be named by,
    /// before anything of the table is made or declared to a group.
    pub(crate) fn create(
        &mut self,
        engine: &StorageEngine,
        table: &str,
        staged: &WriteBuffer,
    ) -> StorageResult<()> {
        let len = table_file_name(table).len();
        if len > MAX_TABLE_FILE_NAME {
            return Err(StorageError::FieldDictionary(
                DictionaryError::NameTooLong {
                    len,
                    max: MAX_TABLE_FILE_NAME,
                },
            ));
        }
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
        let tree = tree_id(table, label);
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
    /// has in the transaction's view, whatever the name is bound to since. The
    /// size of the rows that go with it is taken off `held_bytes`, when the
    /// transaction keeps one.
    pub(crate) fn drop_table(
        &mut self,
        engine: &StorageEngine,
        table: &str,
        staged: &WriteBuffer,
        mut held_bytes: Option<&mut usize>,
    ) -> StorageResult<()> {
        self.hold(engine);
        // Rows written to it go with it.
        self.staged.retain_mut(|staged| {
            let kept = staged.table != table;
            if !kept && let Some(held) = held_bytes.as_deref_mut() {
                // Counted as they are freed, in the one pass over them.
                for (key, value) in std::mem::take(&mut staged.rows) {
                    *held -= key.len() + value.len();
                }
            }
            kept
        });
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
        let tree = tree_id(table, label);
        if let Some(stamp) = registry.stamp(&tree) {
            self.dropped.push(Dropped {
                table: table.to_owned(),
                tree,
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
        if engine.applies_group_log() {
            // The catalog's own tree may still lose the drop to a crash and
            // take it from the log again: the trees go with the log's entries.
            self.dropped.clear();
            return;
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
        self.staged.clear();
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

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
