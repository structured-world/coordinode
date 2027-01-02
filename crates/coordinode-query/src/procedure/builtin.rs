//! The CE built-in procedures.

use std::sync::Arc;

use coordinode_core::graph::types::Value;

use super::{
    Procedure, ProcedureMode, ProcedureSignature, ValueType, listed_rows_bytes, shown_value,
    text_value,
};
use crate::executor::runner::{ExecutionContext, ExecutionError};

/// Every built-in procedure.
pub(super) fn procedures() -> Vec<Arc<dyn Procedure>> {
    let mut all: Vec<Arc<dyn Procedure>> = vec![
        Arc::new(ListProcedures::new()),
        Arc::new(ListFunctions::new()),
    ];
    all.extend(crate::advisor::procedures::procedures());
    all.extend(super::index_builds::procedures());
    all.extend(super::index_checks::procedures());
    all
}

/// `dbms.procedures()`: the procedures this database answers `CALL` with.
struct ListProcedures {
    signature: ProcedureSignature,
}

impl ListProcedures {
    fn new() -> Self {
        Self {
            signature: ProcedureSignature::new(
                "dbms.procedures",
                ProcedureMode::Dbms,
                "Every procedure CALL can run, with its signature, in name order.",
            )
            .output("name", ValueType::String)
            .output("signature", ValueType::String)
            .output("description", ValueType::String)
            .output("mode", ValueType::String),
        }
    }
}

impl Procedure for ListProcedures {
    fn signature(&self) -> &ProcedureSignature {
        &self.signature
    }

    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        let registry = ctx.procedures.ok_or_else(|| {
            ExecutionError::Unsupported("no procedure catalog is available here".into())
        })?;
        let count = registry.iter().count();
        let mut paid = ctx
            .budget
            .reserve(listed_rows_bytes(count, self.signature.outputs.len()))?;
        let mut rows = Vec::with_capacity(count);
        for procedure in registry.iter() {
            let signature = procedure.signature();
            rows.push(vec![
                text_value(&signature.name, &mut paid)?,
                shown_value(signature, &mut paid)?,
                text_value(&signature.description, &mut paid)?,
                text_value(signature.mode.as_str(), &mut paid)?,
            ]);
        }
        paid.keep_until_query_ends();
        Ok(rows)
    }
}

/// `dbms.functions()`: the functions expressions can call.
struct ListFunctions {
    signature: ProcedureSignature,
}

impl ListFunctions {
    fn new() -> Self {
        Self {
            signature: ProcedureSignature::new(
                "dbms.functions",
                ProcedureMode::Dbms,
                "Every function an expression can call, with its signature, in name order.",
            )
            .output("name", ValueType::String)
            .output("signature", ValueType::String)
            .output("category", ValueType::String)
            .output("description", ValueType::String)
            .output("aggregating", ValueType::Boolean),
        }
    }
}

impl Procedure for ListFunctions {
    fn signature(&self) -> &ProcedureSignature {
        &self.signature
    }

    fn call(
        &self,
        ctx: &mut ExecutionContext<'_>,
        _args: Vec<Value>,
    ) -> Result<Vec<Vec<Value>>, ExecutionError> {
        // Compiled in: its size does not depend on the data.
        let functions = crate::function::catalog();
        let mut paid = ctx.budget.reserve(listed_rows_bytes(
            functions.len(),
            self.signature.outputs.len(),
        ))?;
        let mut rows = Vec::with_capacity(functions.len());
        for function in &functions {
            rows.push(vec![
                text_value(function.name, &mut paid)?,
                shown_value(function.signature(), &mut paid)?,
                text_value(function.category, &mut paid)?,
                text_value(function.description, &mut paid)?,
                Value::Bool(function.aggregating),
            ]);
        }
        paid.keep_until_query_ends();
        Ok(rows)
    }
}
