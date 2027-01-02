//! Query normalization and fingerprinting.
//!
//! Normalizes Cypher queries by replacing literal values with `$` placeholders,
//! then computes a 64-bit fingerprint (truncated SHA-256) of the canonical form.
//! This groups queries that differ only by parameter values under a single fingerprint.

use sha2::{Digest, Sha256};

use crate::cypher::ast::{
    BinaryOperator, Clause, Direction, EdgePropertyDecl, Expr, ListPredicateKind,
    MapProjectionItem, MatchClause, NodePattern, Pattern, PatternElement, Query,
    RelationshipPattern, RemoveItem, ReturnItem, SetItem, StringOp, UnaryOperator,
};

/// Normalize an AST query into a canonical string with literals replaced by `$`.
///
/// The canonical form preserves query structure (labels, relationship types,
/// property names, functions) but replaces all literal values with `$`.
/// This means `MATCH (n:User {id: 42})` and `MATCH (n:User {id: 99})`
/// produce the same canonical string.
pub fn normalize(query: &Query) -> String {
    let mut buf = String::with_capacity(256);
    write_query(&mut buf, query);
    buf
}

/// Compute a 64-bit fingerprint from a normalized query string.
///
/// Uses the first 8 bytes of SHA-256 as a compact fingerprint.
/// Collision probability is ~1/2^64 which is acceptable for a 1K-entry registry.
pub fn fingerprint(normalized: &str) -> u64 {
    let hash = Sha256::digest(normalized.as_bytes());
    u64::from_be_bytes([
        hash[0], hash[1], hash[2], hash[3], hash[4], hash[5], hash[6], hash[7],
    ])
}

/// Normalize an AST query and compute its fingerprint in one pass.
pub fn normalize_and_fingerprint(query: &Query) -> (String, u64) {
    let canonical = normalize(query);
    let fp = fingerprint(&canonical);
    (canonical, fp)
}

// --- AST → canonical string writers ---

fn write_query(buf: &mut String, query: &Query) {
    write_joined(buf, &query.clauses, " ", write_clause);
}

/// Each of `items` as `write` writes it, `separator` between them.
fn write_joined<T>(
    buf: &mut String,
    items: &[T],
    separator: &str,
    mut write: impl FnMut(&mut String, &T),
) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            buf.push_str(separator);
        }
        write(buf, item);
    }
}

/// `text` when the statement has what it names.
fn write_if(buf: &mut String, present: bool, text: &str) {
    if present {
        buf.push_str(text);
    }
}

/// `keyword` and `expr` when the statement has the expression.
fn write_optional_expr(buf: &mut String, keyword: &str, expr: Option<&Expr>) {
    if let Some(expr) = expr {
        buf.push_str(keyword);
        write_expr(buf, expr);
    }
}

/// `variable.a.b` for the path `[a, b]`.
fn write_path(buf: &mut String, variable: &str, path: &[String]) {
    write_variable(buf, variable);
    for segment in path {
        buf.push('.');
        buf.push_str(segment);
    }
}

/// `keyword` and the actions it introduces, when there are any.
fn write_set_actions(buf: &mut String, keyword: &str, items: &[SetItem]) {
    if !items.is_empty() {
        buf.push_str(keyword);
        write_set_items(buf, items);
    }
}

/// `<statement><name>`: a statement that is told apart by the name it gives.
fn write_named(buf: &mut String, statement: &str, name: &str) {
    buf.push_str(statement);
    buf.push_str(name);
}

/// `<statement><name> ON :<label>(<properties>)`.
fn write_index(buf: &mut String, statement: &str, name: &str, label: &str, properties: &str) {
    write_named(buf, statement, name);
    write_named(buf, " ON :", label);
    buf.push('(');
    buf.push_str(properties);
    buf.push(')');
}

/// ` WITH (<name>:<type>[ NOT NULL], ...)` of a type that declares
/// properties.
fn write_property_declarations(buf: &mut String, properties: &[EdgePropertyDecl]) {
    if properties.is_empty() {
        return;
    }
    buf.push_str(" WITH (");
    write_joined(buf, properties, ", ", |buf, p| {
        buf.push_str(&p.name);
        buf.push(':');
        buf.push_str(&p.type_name);
        write_if(buf, p.not_null, " NOT NULL");
    });
    buf.push(')');
}

/// A variable as the statement writes it: one with a dot in backticks, which
/// tell it from a property.
fn write_variable(buf: &mut String, name: &str) {
    let quote = if name.contains('.') { "`" } else { "" };
    for part in [quote, name, quote] {
        buf.push_str(part);
    }
}

fn write_clause(buf: &mut String, clause: &Clause) {
    match clause {
        Clause::Match(m) => {
            buf.push_str("MATCH ");
            write_patterns(buf, &m.patterns);
            write_optional_expr(buf, " WHERE ", m.where_clause.as_ref());
        }
        Clause::OptionalMatch(m) => {
            buf.push_str("OPTIONAL MATCH ");
            write_patterns(buf, &m.patterns);
            write_optional_expr(buf, " WHERE ", m.where_clause.as_ref());
        }
        Clause::Where(expr) => {
            buf.push_str("WHERE ");
            write_expr(buf, expr);
        }
        Clause::Return(ret) => {
            buf.push_str("RETURN ");
            write_if(buf, ret.distinct, "DISTINCT ");
            write_return_items(buf, &ret.items);
        }
        Clause::With(with) => {
            buf.push_str("WITH ");
            write_if(buf, with.distinct, "DISTINCT ");
            write_return_items(buf, &with.items);
            write_optional_expr(buf, " WHERE ", with.where_clause.as_ref());
        }
        Clause::Unwind(u) => {
            buf.push_str("UNWIND ");
            write_expr(buf, &u.expr);
            buf.push_str(" AS ");
            write_variable(buf, &u.variable);
        }
        Clause::OrderBy(items) => {
            buf.push_str("ORDER BY ");
            write_joined(buf, items, ", ", |buf, item| {
                write_expr(buf, &item.expr);
                write_if(buf, !item.ascending, " DESC");
            });
        }
        Clause::Skip(expr) => {
            buf.push_str("SKIP ");
            write_expr(buf, expr);
        }
        Clause::Limit(expr) => {
            buf.push_str("LIMIT ");
            write_expr(buf, expr);
        }
        Clause::AsOfTimestamp(expr) => {
            buf.push_str("AS OF TIMESTAMP ");
            write_expr(buf, expr);
        }
        Clause::Create(c) => {
            buf.push_str("CREATE ");
            write_patterns(buf, &c.patterns);
        }
        Clause::Merge(m) => {
            buf.push_str("MERGE ");
            write_pattern(buf, &m.pattern);
            write_set_actions(buf, " ON MATCH SET ", &m.on_match);
            write_set_actions(buf, " ON CREATE SET ", &m.on_create);
        }
        Clause::MergeMany(m) => {
            buf.push_str("MERGE ALL ");
            write_pattern(buf, &m.pattern);
            write_set_actions(buf, " ON MATCH SET ", &m.on_match);
            write_set_actions(buf, " ON CREATE SET ", &m.on_create);
        }
        Clause::Upsert(u) => {
            buf.push_str("UPSERT ");
            write_pattern(buf, &u.pattern);
            write_set_actions(buf, " ON MATCH SET ", &u.on_match);
            if !u.on_create.is_empty() {
                buf.push_str(" ON CREATE CREATE ");
                write_patterns(buf, &u.on_create);
            }
        }
        Clause::Delete(d) => {
            write_if(buf, d.detach, "DETACH ");
            buf.push_str("DELETE ");
            write_joined(buf, &d.exprs, ", ", write_expr);
        }
        Clause::DetachDocument(dd) => {
            buf.push_str("DETACH DOCUMENT ");
            write_path(buf, &dd.source_variable, &dd.property_path);
            buf.push_str(" AS ...");
            write_if(buf, dd.transfer.is_some(), " TRANSFER EDGES");
        }
        Clause::AttachDocument(ad) => {
            buf.push_str("ATTACH (");
            write_variable(buf, &ad.source_variable);
            buf.push_str(")-[:");
            buf.push_str(&ad.edge_type);
            buf.push_str("]->(");
            write_variable(buf, &ad.target_variable);
            buf.push_str(") INTO ");
            write_path(buf, &ad.target_property_variable, &ad.target_property_path);
            write_if(buf, ad.transfer.is_some(), " TRANSFER EDGES");
            write_if(buf, ad.on_conflict_replace, " ON CONFLICT REPLACE");
            write_if(buf, ad.on_remaining_fail, " ON REMAINING FAIL");
        }
        Clause::CreateTrigger(c) => write_named(buf, "CREATE TRIGGER ", &c.name),
        Clause::DropTrigger(c) => write_named(buf, "DROP TRIGGER ", &c.name),
        Clause::ShowTriggers => buf.push_str("SHOW TRIGGERS"),
        Clause::ShowSessions => buf.push_str("SHOW SESSIONS"),
        Clause::ShowTransactions => buf.push_str("SHOW TRANSACTIONS"),
        Clause::ShowChangeStreams => buf.push_str("SHOW CHANGE STREAMS"),
        Clause::AlterTrigger(c) => write_named(buf, "ALTER TRIGGER ", &c.name),
        Clause::MergeNodes(mn) => {
            buf.push_str("MERGE NODES (");
            write_variable(buf, &mn.source_a);
            buf.push_str(", ");
            write_variable(buf, &mn.source_b);
            buf.push_str(") INTO ");
            write_variable(buf, &mn.target);
            // Fingerprint omits conflict/duplicate strategy details — same shape
            // regardless of resolution policy keeps cache hit rates high.
            write_if(buf, mn.transfer_edges.is_some(), " TRANSFER EDGES");
            write_if(
                buf,
                mn.transfer_edge_properties,
                " TRANSFER EDGE PROPERTIES",
            );
        }
        Clause::CloneNode(cn) => {
            buf.push_str("CLONE NODE ");
            write_variable(buf, &cn.source);
            buf.push_str(" AS ");
            write_variable(buf, &cn.target);
            // Fingerprint keeps only the structural shape: WITH EDGES changes the
            // plan (edge cloning), WITH PROPERTIES / SET details do not.
            write_if(buf, cn.with_edges, " WITH EDGES");
        }
        Clause::RetypeNode(rn) => {
            buf.push_str("RETYPE NODE ");
            write_variable(buf, &rn.variable);
            buf.push_str(" TO ");
            buf.push_str(&rn.label);
        }
        Clause::RedirectEdges(re) => {
            buf.push_str("REDIRECT EDGES FROM ");
            write_variable(buf, &re.source);
            buf.push_str(" TO ");
            write_variable(buf, &re.target);
            // Type filter and direction change the plan shape; concrete type
            // names do not (same cache slot regardless of which types).
            write_if(buf, re.edge_types.is_some(), " TYPES");
            buf.push_str(match re.direction {
                crate::cypher::ast::RedirectDirection::Both => "",
                crate::cypher::ast::RedirectDirection::Outgoing => " OUTGOING",
                crate::cypher::ast::RedirectDirection::Incoming => " INCOMING",
            });
        }
        Clause::Set(items, _violation_mode) => {
            buf.push_str("SET ");
            write_set_items(buf, items);
        }
        Clause::Remove(items) => {
            buf.push_str("REMOVE ");
            write_joined(buf, items, ", ", write_remove_item);
        }
        Clause::Call(cc) => {
            buf.push_str("CALL ");
            buf.push_str(&cc.procedure);
            buf.push('(');
            write_joined(buf, &cc.args, ", ", write_expr);
            buf.push(')');
        }
        Clause::AlterLabel(ac) => {
            buf.push_str("ALTER LABEL ");
            buf.push_str(&ac.label);
            buf.push_str(" SET SCHEMA ");
            buf.push_str(&ac.mode);
        }
        Clause::AlterLabelHistory(c) => {
            buf.push_str("ALTER LABEL ");
            buf.push_str(&c.label);
            buf.push_str(" SET history.layout = '");
            buf.push_str(crate::planner::cypher_types::history(c.layout).name());
            buf.push('\'');
        }
        Clause::AlterNodeTypeImplies(c) => {
            buf.push_str("ALTER NODE TYPE ");
            buf.push_str(&c.label);
            buf.push_str(" SET IMPLIES (");
            buf.push_str(&c.implies.join(", "));
            buf.push(')');
        }
        Clause::CreateTextIndex(c) => {
            let props: Vec<&str> = c.fields.iter().map(|f| f.property.as_str()).collect();
            write_index(
                buf,
                "CREATE TEXT INDEX ",
                &c.name,
                &c.label,
                &props.join(", "),
            );
        }
        Clause::DropTextIndex(c) => write_named(buf, "DROP TEXT INDEX ", &c.name),
        Clause::CreateEncryptedIndex(c) => write_index(
            buf,
            "CREATE ENCRYPTED INDEX ",
            &c.name,
            &c.label,
            &c.property,
        ),
        Clause::DropEncryptedIndex(c) => write_named(buf, "DROP ENCRYPTED INDEX ", &c.name),
        Clause::CreateIndex(c) => {
            write_index(buf, "CREATE INDEX ", &c.name, &c.label, &c.property);
        }
        Clause::DropIndex(c) => write_named(buf, "DROP INDEX ", &c.name),
        Clause::CreateConstraint(c) => {
            buf.push_str("CREATE CONSTRAINT FOR :");
            buf.push_str(&c.label);
            buf.push('(');
            buf.push_str(&c.properties.join(","));
            buf.push_str(") ");
            buf.push_str(&crate::planner::cypher_types::constraint(c.kind).to_string());
        }
        Clause::DropConstraint(c) => write_named(buf, "DROP CONSTRAINT ", &c.name),
        Clause::AlterIndex(c) => {
            buf.push_str("ALTER INDEX ");
            buf.push_str(&c.name);
            buf.push_str(" SET MAINTENANCE");
        }
        Clause::Reindex(c) => write_named(buf, "REINDEX ", &c.name),
        Clause::AlterNamespaceIndexDefault(_) => {
            buf.push_str("ALTER NAMESPACE SET INDEX MAINTENANCE");
        }
        Clause::CreateNamespace(c) => write_named(buf, "CREATE NAMESPACE ", &c.name),
        Clause::DropNamespace(c) => write_named(buf, "DROP NAMESPACE ", &c.name),
        Clause::SetNamespaceStorage(c) => {
            buf.push_str("ALTER NAMESPACE ");
            buf.push_str(&c.name);
            buf.push_str(" SET STORAGE");
        }
        Clause::ShowNamespaces => buf.push_str("SHOW NAMESPACES"),
        // The kind of change only: the principals a statement names are
        // identities, not part of a query's shape.
        Clause::Access(change) => buf.push_str(access_kind(change)),
        Clause::CreateVectorIndex(c) => {
            write_index(buf, "CREATE VECTOR INDEX ", &c.name, &c.label, &c.property);
        }
        Clause::DropVectorIndex(c) => write_named(buf, "DROP VECTOR INDEX ", &c.name),
        Clause::CreateEdgeType(c) => {
            write_named(buf, "CREATE EDGE TYPE ", &c.name);
            write_if(buf, c.temporal, " TEMPORAL");
            write_property_declarations(buf, &c.properties);
            if let Some(column) = &c.discriminated_by {
                buf.push_str(" DISCRIMINATED BY (");
                buf.push_str(column);
                buf.push(')');
            }
        }
        Clause::CreateNodeType(c) => {
            write_named(buf, "CREATE NODE TYPE ", &c.name);
            write_if(buf, c.temporal, " TEMPORAL");
            write_property_declarations(buf, &c.properties);
        }
        Clause::CreateTable(c) => {
            write_named(buf, "CREATE TABLE ", &c.name);
            buf.push_str(" (");
            write_joined(buf, &c.columns, ", ", |buf, col| {
                buf.push_str(&col.name);
                buf.push(' ');
                buf.push_str(&col.type_name);
                write_if(buf, col.primary_key, " PRIMARY KEY");
                write_if(buf, col.not_null, " NOT NULL");
                write_if(buf, col.unique, " UNIQUE");
            });
            buf.push(')');
            buf.push_str(match c.layout {
                crate::cypher::ast::TableStorageLayout::Columnar => " STORAGE COLUMNAR",
                crate::cypher::ast::TableStorageLayout::Row => " STORAGE ROW",
            });
        }
        Clause::DropTable(c) => write_named(buf, "DROP TABLE ", &c.name),
        Clause::Foreach(fc) => {
            buf.push_str("FOREACH (");
            write_variable(buf, &fc.variable);
            buf.push_str(" IN ");
            write_expr(buf, &fc.list);
            buf.push_str(" | ");
            write_joined(buf, &fc.body, " ", write_clause);
            buf.push(')');
        }
        Clause::CallSubquery(cs) => {
            write_if(buf, cs.optional, "OPTIONAL ");
            buf.push_str("CALL { ");
            write_joined(buf, &cs.body, " ", write_clause);
            buf.push_str(" }");
        }
    }
}

/// The statement an ACL change is written as, without its operands.
fn access_kind(change: &coordinode_cypher::syntax::AccessChange) -> &'static str {
    use coordinode_cypher::syntax::AccessChange as C;
    match change {
        C::Grant { .. } | C::DeploymentRights { .. } | C::GrantRole { .. } => "GRANT",
        C::Revoke { .. } | C::RevokeGrant { .. } | C::RevokeRole { .. } => "REVOKE",
        C::Transfer { .. } | C::TransferRole { .. } => "TRANSFER",
        C::CreateRole { .. } => "CREATE ROLE",
        C::DropRole { .. } => "DROP ROLE",
        C::RoleEligible { .. } => "ALTER ROLE",
    }
}

fn write_patterns(buf: &mut String, patterns: &[Pattern]) {
    write_joined(buf, patterns, ", ", write_pattern);
}

fn write_pattern(buf: &mut String, pattern: &Pattern) {
    if let Some(path) = &pattern.path_variable {
        write_variable(buf, path);
        buf.push_str(" = ");
    }
    write_if(buf, pattern.shortest_path, "shortestPath(");
    for elem in &pattern.elements {
        match elem {
            PatternElement::Node(n) => write_node_pattern(buf, n),
            PatternElement::Relationship(r) => write_relationship_pattern(buf, r),
        }
    }
    write_if(buf, pattern.shortest_path, ")");
}

fn write_node_pattern(buf: &mut String, node: &NodePattern) {
    buf.push('(');
    write_variable(buf, node.variable.as_deref().unwrap_or_default());
    for label in &node.labels {
        buf.push(':');
        buf.push_str(label);
    }
    write_pattern_properties(buf, &node.properties);
    buf.push(')');
}

fn write_relationship_pattern(buf: &mut String, rel: &RelationshipPattern) {
    buf.push_str(match rel.direction {
        Direction::Incoming => "<-[",
        Direction::Outgoing | Direction::Both => "-[",
    });
    write_variable(buf, rel.variable.as_deref().unwrap_or_default());
    write_if(buf, !rel.rel_types.is_empty(), ":");
    write_joined(buf, &rel.rel_types, "|", |buf, rel_type| {
        buf.push_str(rel_type);
    });
    if let Some(length) = &rel.length {
        buf.push('*');
        if let Some(min) = length.min {
            buf.push_str(&min.to_string());
        }
        buf.push_str("..");
        if let Some(max) = length.max {
            buf.push_str(&max.to_string());
        }
    }
    write_pattern_properties(buf, &rel.properties);
    buf.push_str(match rel.direction {
        Direction::Outgoing => "]->",
        Direction::Incoming | Direction::Both => "]-",
    });
}

/// ` {<key>: <value>, ...}` of a pattern that names properties.
fn write_pattern_properties(buf: &mut String, properties: &[(String, Expr)]) {
    if !properties.is_empty() {
        buf.push_str(" {");
        write_prop_map(buf, properties);
        buf.push('}');
    }
}

fn write_prop_map(buf: &mut String, props: &[(String, Expr)]) {
    write_joined(buf, props, ", ", |buf, (key, val)| {
        buf.push_str(key);
        buf.push_str(": ");
        write_expr(buf, val);
    });
}

fn write_return_items(buf: &mut String, items: &[ReturnItem]) {
    write_joined(buf, items, ", ", |buf, item| {
        write_expr(buf, &item.expr);
        if let Some(alias) = &item.alias {
            buf.push_str(" AS ");
            write_variable(buf, alias);
        }
    });
}

fn write_remove_item(buf: &mut String, item: &RemoveItem) {
    match item {
        RemoveItem::Property { variable, property } => {
            write_path(buf, variable, core::slice::from_ref(property));
        }
        RemoveItem::PropertyPath { variable, path } => write_path(buf, variable, path),
        RemoveItem::Label { variable, label } => {
            write_variable(buf, variable);
            buf.push(':');
            buf.push_str(label);
        }
    }
}

fn write_set_items(buf: &mut String, items: &[SetItem]) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            buf.push_str(", ");
        }
        match item {
            SetItem::Property {
                variable,
                property,
                expr,
            } => {
                write_path(buf, variable, core::slice::from_ref(property));
                buf.push_str(" = ");
                write_expr(buf, expr);
            }
            SetItem::PropertyPath {
                variable,
                path,
                expr,
            } => {
                write_path(buf, variable, path);
                buf.push_str(" = ");
                write_expr(buf, expr);
            }
            SetItem::DocFunction {
                function,
                variable,
                path,
                value_expr,
            } => {
                buf.push_str(function);
                buf.push('(');
                write_path(buf, variable, path);
                buf.push_str(", ");
                write_expr(buf, value_expr);
                buf.push(')');
            }
            SetItem::AddLabel { variable, label } => {
                write_variable(buf, variable);
                buf.push(':');
                buf.push_str(label);
            }
            SetItem::ReplaceProperties { variable, expr } => {
                write_variable(buf, variable);
                buf.push_str(" = ");
                write_expr(buf, expr);
            }
            SetItem::MergeProperties { variable, expr } => {
                write_variable(buf, variable);
                buf.push_str(" += ");
                write_expr(buf, expr);
            }
        }
    }
}

/// `<keyword> { MATCH <patterns>[ WHERE <predicate>]` of a subquery, left open.
fn write_subquery(buf: &mut String, keyword: &str, body: &MatchClause) {
    buf.push_str(keyword);
    buf.push_str(" { MATCH ");
    write_patterns(buf, &body.patterns);
    write_optional_expr(buf, " WHERE ", body.where_clause.as_ref());
}

/// Write an expression to the canonical string.
///
/// Literals are replaced with `$` — this is the core normalization step.
/// All other expression types preserve their structure.
fn write_expr(buf: &mut String, expr: &Expr) {
    match expr {
        // Core normalization: all literals become `$`
        Expr::Literal(_) => buf.push('$'),

        Expr::Parameter(name) => {
            buf.push('$');
            buf.push_str(name);
        }
        Expr::Variable(name) => write_variable(buf, name),
        Expr::Star => buf.push('*'),

        Expr::PropertyAccess { expr, property } => {
            write_expr(buf, expr);
            buf.push('.');
            buf.push_str(property);
        }
        Expr::BinaryOp { left, op, right } => {
            buf.push('(');
            write_expr(buf, left);
            buf.push(' ');
            buf.push_str(binary_op_str(op));
            buf.push(' ');
            write_expr(buf, right);
            buf.push(')');
        }
        Expr::UnaryOp { op, expr } => {
            buf.push_str(unary_op_str(op));
            buf.push(' ');
            write_expr(buf, expr);
        }
        Expr::FunctionCall {
            name,
            args,
            distinct,
        } => {
            buf.push_str(name);
            buf.push('(');
            write_if(buf, *distinct, "DISTINCT ");
            write_joined(buf, args, ", ", write_expr);
            buf.push(')');
        }
        Expr::List(items) => {
            buf.push('[');
            write_joined(buf, items, ", ", write_expr);
            buf.push(']');
        }
        Expr::MapLiteral(entries) => {
            buf.push('{');
            write_prop_map(buf, entries);
            buf.push('}');
        }
        Expr::In { expr, list } => {
            write_expr(buf, expr);
            buf.push_str(" IN ");
            write_expr(buf, list);
        }
        Expr::IsNull { expr, negated } => {
            write_expr(buf, expr);
            buf.push_str(if *negated { " IS NOT NULL" } else { " IS NULL" });
        }
        Expr::IsTyped {
            expr,
            type_name,
            negated,
        } => {
            write_expr(buf, expr);
            buf.push_str(if *negated { " IS NOT :: " } else { " IS :: " });
            buf.push_str(type_name);
        }
        Expr::StringMatch { expr, op, pattern } => {
            write_expr(buf, expr);
            buf.push(' ');
            buf.push_str(string_op_str(op));
            buf.push(' ');
            write_expr(buf, pattern);
        }
        Expr::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            buf.push_str("CASE");
            write_optional_expr(buf, " ", operand.as_deref());
            for (when, then) in when_clauses {
                buf.push_str(" WHEN ");
                write_expr(buf, when);
                buf.push_str(" THEN ");
                write_expr(buf, then);
            }
            write_optional_expr(buf, " ELSE ", else_clause.as_deref());
            buf.push_str(" END");
        }
        Expr::MapProjection { expr, items } => {
            write_expr(buf, expr);
            buf.push('{');
            write_joined(buf, items, ",", |buf, item| match item {
                MapProjectionItem::Property(p) => {
                    buf.push('.');
                    buf.push_str(p);
                }
                MapProjectionItem::Computed(alias, value) => {
                    buf.push_str(alias);
                    buf.push(':');
                    write_expr(buf, value);
                }
            });
            buf.push('}');
        }
        Expr::PatternPredicate(pattern) => {
            buf.push_str("PATTERN_PRED");
            write_pattern(buf, pattern);
        }
        Expr::Subscript { expr, index } => {
            write_expr(buf, expr);
            buf.push('[');
            write_expr(buf, index);
            buf.push(']');
        }
        Expr::Slice { expr, start, end } => {
            write_expr(buf, expr);
            buf.push('[');
            write_optional_expr(buf, "", start.as_deref());
            buf.push_str("..");
            write_optional_expr(buf, "", end.as_deref());
            buf.push(']');
        }
        Expr::ExistsSubquery(mc) => {
            write_subquery(buf, "EXISTS", mc);
            buf.push_str(" }");
        }
        Expr::CountSubquery(mc) => {
            write_subquery(buf, "COUNT", mc);
            buf.push_str(" }");
        }
        Expr::CollectSubquery { match_clause, expr } => {
            write_subquery(buf, "COLLECT", match_clause);
            buf.push_str(" RETURN ");
            write_expr(buf, expr);
            buf.push_str(" }");
        }
        Expr::PatternComprehension {
            pattern,
            where_clause,
            map,
        } => {
            buf.push('[');
            write_pattern(buf, pattern);
            write_optional_expr(buf, " WHERE ", where_clause.as_deref());
            buf.push_str(" | ");
            write_expr(buf, map);
            buf.push(']');
        }
        Expr::ListComprehension {
            var,
            list,
            pred,
            map,
        } => {
            buf.push('[');
            write_variable(buf, var);
            buf.push_str(" IN ");
            write_expr(buf, list);
            write_optional_expr(buf, " WHERE ", pred.as_deref());
            write_optional_expr(buf, " | ", map.as_deref());
            buf.push(']');
        }
        Expr::ListPredicate {
            kind,
            var,
            list,
            pred,
        } => {
            buf.push_str(match kind {
                ListPredicateKind::All => "all(",
                ListPredicateKind::Any => "any(",
                ListPredicateKind::None => "none(",
                ListPredicateKind::Single => "single(",
            });
            write_variable(buf, var);
            buf.push_str(" IN ");
            write_expr(buf, list);
            buf.push_str(" WHERE ");
            write_expr(buf, pred);
            buf.push(')');
        }
        Expr::Reduce {
            acc,
            init,
            var,
            list,
            expr,
        } => {
            buf.push_str("reduce(");
            write_variable(buf, acc);
            buf.push('=');
            write_expr(buf, init);
            buf.push_str(", ");
            write_variable(buf, var);
            buf.push_str(" IN ");
            write_expr(buf, list);
            buf.push_str(" | ");
            write_expr(buf, expr);
            buf.push(')');
        }
    }
}

fn binary_op_str(op: &BinaryOperator) -> &'static str {
    match op {
        BinaryOperator::Add => "+",
        BinaryOperator::Sub => "-",
        BinaryOperator::Mul => "*",
        BinaryOperator::Div => "/",
        BinaryOperator::Modulo => "%",
        BinaryOperator::Eq => "=",
        BinaryOperator::Neq => "<>",
        BinaryOperator::Lt => "<",
        BinaryOperator::Lte => "<=",
        BinaryOperator::Gt => ">",
        BinaryOperator::Gte => ">=",
        BinaryOperator::And => "AND",
        BinaryOperator::Or => "OR",
        BinaryOperator::Xor => "XOR",
    }
}

fn unary_op_str(op: &UnaryOperator) -> &'static str {
    match op {
        UnaryOperator::Not => "NOT",
        UnaryOperator::Neg => "-",
    }
}

fn string_op_str(op: &StringOp) -> &'static str {
    match op {
        StringOp::StartsWith => "STARTS WITH",
        StringOp::EndsWith => "ENDS WITH",
        StringOp::Contains => "CONTAINS",
        StringOp::Regex => "=~",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
