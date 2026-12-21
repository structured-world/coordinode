//! A pass of the compaction monitor stopped between its two halves: the
//! tables are listed and not yet judged. What a test needs to put a drop
//! between them, where the monitor's own thread lets nobody in.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use super::{
    CompactionStrategyKind, MonitorConfig, MonitoredTree, PressureTally, refresh_tables,
    request_queue,
};
use crate::engine::coordinator::GcWatermarks;
use crate::engine::flush::{TableSource, TableTree};

/// A monitor pass over the tables it listed.
pub(crate) struct ListedPass {
    cfg: MonitorConfig,
    tables: HashMap<lsm_tree::TreeId, MonitoredTree>,
}

impl ListedPass {
    /// The pass that listed `tables`, by the monitor's own refresh.
    pub(crate) fn over(tables: Vec<TableTree>) -> Self {
        // Its requests go nowhere: the pass judges, it compacts nothing.
        let (sender, _requests) = request_queue();
        let cfg = MonitorConfig {
            sender,
            gc_watermarks: GcWatermarks::uniform(&Arc::new(AtomicU64::new(0))),
            l0_urgent_threshold: 8,
            debt_urgent_bytes: 0,
            write_pressure: Arc::new(AtomicU8::new(0)),
            shutdown: Arc::new(AtomicBool::new(false)),
            strategy: CompactionStrategyKind::Leveled,
            tables: None,
            copies: Box::new(|| false),
        };
        let source: TableSource = Box::new(move || tables.clone());
        let mut tables = HashMap::new();
        refresh_tables(&source, &cfg, &mut tables);
        Self { cfg, tables }
    }

    /// Judge every table listed, as the monitor does; how many were still
    /// open to be judged.
    pub(crate) fn judge(&self) -> usize {
        let mut pressure = PressureTally::default();
        self.tables
            .values()
            .filter(|monitored| {
                // No worker takes the request an earlier call made.
                monitored.queued.store(false, Ordering::Release);
                pressure.judge(monitored, &self.cfg).is_some()
            })
            .count()
    }
}
