//! SQL query frontend.
//!
//! The second [`QueryFrontend`] implementation:
//! it parses SQL with `sqlparser` and lowers the SQL AST **natively** into the
//! same language-neutral [`LogicalPlan`] that Cypher lowers into — never a
//! translation of SQL into Cypher. This validates that the planner / executor /
//! advisor are genuinely dialect-agnostic (the trait is not single-impl).
//!
//! Scope today: `CREATE TABLE` / `DROP TABLE` (row storage), `INSERT ... VALUES`,
//! `SELECT` (single table, projection, `WHERE`), `UPDATE`, and `DELETE` — the
//! full single-table CRUD surface. A SQL table name is a label; a row is a node.
//! Joins and the columnar `STORAGE` clause lower in later increments.

use sqlparser::ast::{
    ColumnOption, CreateTable as SqlCreateTable, DataType, Expr as SqlExpr, Insert, ObjectName,
    ObjectType, Query as SqlQuery, SelectItem, SetExpr, Statement, TableConstraint, TableFactor,
    Value as SqlValue,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, Tokenizer};

use core::fmt::Write;
use core::iter::Peekable;

use coordinode_core::graph::types::{Value, VectorConsistencyMode};
use coordinode_core::txn::read_consistency::ReadConsistencyMode;

use crate::cypher::errors::{ErrorSpan, ParseError};
use crate::frontend::{FrontendError, ParsedQuery, QueryFrontend, StatementWrites};
use crate::plan::expr::{BinOp, Expr};
use crate::plan::{SetItem, ViolationMode};
use crate::planner::logical::{LogicalOp, LogicalPlan, ProjectItem};

/// The SQL frontend: `sqlparser` parse + native lowering into the neutral IR.
///
/// Both entry points require at least a 2 MiB host thread stack. Before AST
/// construction they refuse inputs over 1 MiB, 4096 non-whitespace tokens or
/// 64 structural tokens (keywords and punctuation, excluding commas and
/// semicolons). Non-keyword identifiers and scalar string/number literals add width,
/// not structural cost. The parser additionally permits 16 recursive entries.
/// These safety ceilings also bound canonicalization, lowering and destruction;
/// they are not truncation rules and cannot be raised by an input query.
#[derive(Debug, Clone, Copy, Default)]
pub struct SqlFrontend;

// Bound syntax before constructing an AST: recursive-descent limits alone do
// not bound left-deep expression trees or their formatting and destruction.
const MAX_INPUT_BYTES: usize = 1024 * 1024;
const MAX_SYNTAX_TOKENS: usize = 4096;
const MAX_STRUCTURAL_TOKENS: usize = 64;
const MAX_PARSER_DEPTH: usize = 16;

impl SqlFrontend {
    /// Create a SQL frontend.
    pub fn new() -> Self {
        Self
    }
}

impl QueryFrontend for SqlFrontend {
    fn parse(&self, text: &str) -> Result<ParsedQuery, FrontendError> {
        if let Some((root, canonical)) = namespace_statement(text)? {
            let fingerprint = crate::advisor::fingerprint::fingerprint(&canonical);
            return Ok(ParsedQuery {
                writes: StatementWrites {
                    clauses: !matches!(root, LogicalOp::ShowNamespaces),
                    calls: Vec::new(),
                },
                plan: LogicalPlan {
                    root,
                    snapshot_ts: None,
                    vector_consistency: VectorConsistencyMode::default(),
                    read_consistency: ReadConsistencyMode::default(),
                },
                canonical,
                fingerprint,
                vector_consistency_hinted: false,
                vector_build_wait: None,
                text_searches: None,
                asked_revisions: None,
            });
        }
        let statements = parse_bounded(text)?;
        let [statement] = statements.as_slice() else {
            return Err(FrontendError::Message(
                "exactly one SQL statement is supported per query".into(),
            ));
        };
        let root = lower_statement(statement)?;
        // Canonical form + fingerprint from the re-serialized AST (stable
        // across whitespace / casing differences in the surface text).
        let canonical = canonical_sql(&statements)?;
        let fingerprint = crate::advisor::fingerprint::fingerprint(&canonical);
        Ok(ParsedQuery {
            plan: LogicalPlan {
                root,
                snapshot_ts: None,
                vector_consistency: VectorConsistencyMode::default(),
                read_consistency: ReadConsistencyMode::default(),
            },
            canonical,
            fingerprint,
            // SQL has no query hints.
            vector_consistency_hinted: false,
            vector_build_wait: None,
            // Every statement but a query changes rows or tables; SQL here
            // calls no procedures.
            writes: StatementWrites {
                clauses: !matches!(statement, Statement::Query(_)),
                calls: Vec::new(),
            },
            // SQL here has no text search.
            text_searches: None,
            // Nor any call for a record's revision.
            asked_revisions: None,
        })
    }

    fn fingerprint(&self, text: &str) -> Result<(String, u64), FrontendError> {
        if let Some((_, canonical)) = namespace_statement(text)? {
            let fingerprint = crate::advisor::fingerprint::fingerprint(&canonical);
            return Ok((canonical, fingerprint));
        }
        let statements = parse_bounded(text)?;
        let canonical = canonical_sql(&statements)?;
        let fingerprint = crate::advisor::fingerprint::fingerprint(&canonical);
        Ok((canonical, fingerprint))
    }
}

/// Format directly into the owned result, without a string per statement or
/// another copy of the complete canonical query when joining statements.
fn canonical_sql(statements: &[Statement]) -> Result<String, FrontendError> {
    let mut canonical = String::new();
    for (index, statement) in statements.iter().enumerate() {
        if index != 0 {
            canonical.push_str("; ");
        }
        write!(&mut canonical, "{statement}")
            .map_err(|_| FrontendError::Message("SQL canonical formatting failed".into()))?;
    }
    Ok(canonical)
}

/// Admit the complete input before any AST construction, including queries
/// that later fail to parse or lower. Tokens are moved into the parser once.
fn parse_bounded(text: &str) -> Result<Vec<Statement>, FrontendError> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(FrontendError::Message(format!(
            "SQL input byte limit exceeded (maximum {MAX_INPUT_BYTES})"
        )));
    }
    let tokens = Tokenizer::new(&GenericDialect, text)
        .tokenize_with_location()
        .map_err(|error| {
            let at = |place: u64| usize::try_from(place).unwrap_or(usize::MAX);
            let (line, col) = (at(error.location.line), at(error.location.column));
            syntax_err(format!("SQL tokenize error: {error}"), line, col, text)
        })?;
    let mut syntax_tokens = 0;
    let mut structural_tokens = 0;
    for token in &tokens {
        if matches!(token.token, Token::Whitespace(_)) {
            continue;
        }
        if syntax_tokens == MAX_SYNTAX_TOKENS {
            return Err(FrontendError::Message(format!(
                "SQL syntax token limit exceeded (maximum {MAX_SYNTAX_TOKENS})"
            )));
        }
        syntax_tokens += 1;
        // Identifiers, literals and list separators add width but cannot
        // introduce a recursive SQL edge without punctuation or a keyword.
        match &token.token {
            Token::Word(word) if word.keyword == Keyword::NoKeyword => continue,
            Token::Number(..)
            | Token::SingleQuotedString(_)
            | Token::DoubleQuotedString(_)
            | Token::Comma
            | Token::SemiColon => continue,
            _ => {}
        }
        if structural_tokens == MAX_STRUCTURAL_TOKENS {
            return Err(FrontendError::Message(format!(
                "SQL structural token limit exceeded (maximum {MAX_STRUCTURAL_TOKENS})"
            )));
        }
        structural_tokens += 1;
    }
    Parser::new(&GenericDialect)
        .with_recursion_limit(MAX_PARSER_DEPTH)
        .with_tokens_with_locations(tokens)
        .parse_statements()
        .map_err(|error| sql_err(error, text))
}

/// The deployment's namespace catalog statements, which the SQL grammar
/// has no words for: `CREATE NAMESPACE [IF NOT EXISTS] name`, `DROP
/// NAMESPACE [IF EXISTS] name` and `SHOW NAMESPACES`, worded as MySQL words
/// its database catalog. Recognised from the same tokens the parser reads,
/// so a quoted name is the text inside its quotes. `None` for any other
/// statement.
fn namespace_statement(text: &str) -> Result<Option<(LogicalOp, String)>, FrontendError> {
    if text.len() > MAX_INPUT_BYTES {
        return Ok(None);
    }
    let Ok(tokens) = Tokenizer::new(&GenericDialect, text).tokenize() else {
        // Not a statement of these: the parser reports what is wrong.
        return Ok(None);
    };
    let mut words = tokens
        .iter()
        .filter(|t| !matches!(t, Token::Whitespace(_)))
        .peekable();
    let verb = match words.next() {
        Some(Token::Word(w)) if w.quote_style.is_none() => w.value.to_ascii_uppercase(),
        _ => return Ok(None),
    };
    let object = match verb.as_str() {
        "SHOW" => "NAMESPACES",
        "CREATE" | "DROP" | "ALTER" => "NAMESPACE",
        _ => return Ok(None),
    };
    if !is_keyword(words.peek(), object) {
        return Ok(None);
    }
    words.next();
    match verb.as_str() {
        "CREATE" => create_namespace(&mut words),
        "DROP" => drop_namespace(&mut words),
        "ALTER" => alter_namespace(&mut words),
        _ => {
            end_of_statement(&mut words)?;
            Ok((LogicalOp::ShowNamespaces, "SHOW NAMESPACES".to_owned()))
        }
    }
    .map(Some)
}

/// Whether `token` is the unquoted word `word`, in any case.
fn is_keyword(token: Option<&&Token>, word: &str) -> bool {
    matches!(token, Some(Token::Word(w)) if w.quote_style.is_none() && w.value.eq_ignore_ascii_case(word))
}

/// The rest of `CREATE NAMESPACE [IF NOT EXISTS] name [WITH (...)]`, and the
/// statement as it is spelled.
fn create_namespace<'a>(
    words: &mut Peekable<impl Iterator<Item = &'a Token>>,
) -> Result<(LogicalOp, String), FrontendError> {
    let if_not_exists = is_keyword(words.peek(), "IF");
    if if_not_exists {
        words.next();
        if !is_keyword(words.next().as_ref(), "NOT") {
            return Err(unsupported("CREATE NAMESPACE IF without NOT EXISTS"));
        }
        if !is_keyword(words.next().as_ref(), "EXISTS") {
            return Err(unsupported("NAMESPACE IF without EXISTS"));
        }
    }
    let name = namespace_name(words, "CREATE")?;
    let storage = if is_keyword(words.peek(), "WITH") {
        words.next();
        storage_settings(words)?
    } else {
        coordinode_core::namespace::NamespaceStorage::default()
    };
    end_of_statement(words)?;
    let guard = if if_not_exists { "IF NOT EXISTS " } else { "" };
    let canonical = format!(
        "CREATE NAMESPACE {guard}{name}{}",
        storage_text(" WITH ", &storage)
    );
    let op = LogicalOp::CreateNamespace {
        name,
        if_not_exists,
        storage,
    };
    Ok((op, canonical))
}

/// The rest of `DROP NAMESPACE [IF EXISTS] name`, and the statement as it is
/// spelled.
fn drop_namespace<'a>(
    words: &mut Peekable<impl Iterator<Item = &'a Token>>,
) -> Result<(LogicalOp, String), FrontendError> {
    let if_exists = is_keyword(words.peek(), "IF");
    if if_exists {
        words.next();
        if !is_keyword(words.next().as_ref(), "EXISTS") {
            return Err(unsupported("NAMESPACE IF without EXISTS"));
        }
    }
    let name = namespace_name(words, "DROP")?;
    end_of_statement(words)?;
    let guard = if if_exists { "IF EXISTS " } else { "" };
    let canonical = format!("DROP NAMESPACE {guard}{name}");
    Ok((LogicalOp::DropNamespace { name, if_exists }, canonical))
}

/// The rest of `ALTER NAMESPACE name SET STORAGE (...)`, and the statement as
/// it is spelled.
fn alter_namespace<'a>(
    words: &mut Peekable<impl Iterator<Item = &'a Token>>,
) -> Result<(LogicalOp, String), FrontendError> {
    let name = namespace_name(words, "ALTER")?;
    if !is_keyword(words.next().as_ref(), "SET") || !is_keyword(words.next().as_ref(), "STORAGE") {
        return Err(unsupported("ALTER NAMESPACE other than SET STORAGE"));
    }
    let change = storage_settings(words)?;
    end_of_statement(words)?;
    let canonical = format!(
        "ALTER NAMESPACE {name} SET STORAGE{}",
        storage_text(" ", &change)
    );
    Ok((LogicalOp::SetNamespaceStorage { name, change }, canonical))
}

/// The name a namespace statement of `verb` gives next.
fn namespace_name<'a>(
    words: &mut impl Iterator<Item = &'a Token>,
    verb: &str,
) -> Result<String, FrontendError> {
    match words.next() {
        Some(Token::Word(w)) => Ok(w.value.clone()),
        _ => Err(unsupported(&format!("{verb} NAMESPACE without a name"))),
    }
}

/// The settings `(key: value, ...)` of a namespace statement, read from its
/// tokens.
fn storage_settings<'a>(
    words: &mut impl Iterator<Item = &'a Token>,
) -> Result<coordinode_core::namespace::NamespaceStorage, FrontendError> {
    use coordinode_core::namespace::{NamespaceStorage, StorageSetting};
    if !matches!(words.next(), Some(Token::LParen)) {
        return Err(unsupported("storage settings start with '('"));
    }
    let mut settings: Vec<(String, StorageSetting<'a>)> = Vec::new();
    loop {
        let key = match words.next() {
            Some(Token::Word(w)) => w.value.clone(),
            _ => return Err(unsupported("a storage setting needs a name")),
        };
        if !matches!(words.next(), Some(Token::Colon)) {
            return Err(unsupported(&format!("storage setting '{key}' needs ':'")));
        }
        let value = match words.next() {
            Some(Token::SingleQuotedString(text) | Token::DoubleQuotedString(text)) => {
                StorageSetting::Text(text.as_str())
            }
            Some(Token::Word(w))
                if w.quote_style.is_none() && w.value.eq_ignore_ascii_case("true") =>
            {
                StorageSetting::Bool(true)
            }
            Some(Token::Word(w))
                if w.quote_style.is_none() && w.value.eq_ignore_ascii_case("false") =>
            {
                StorageSetting::Bool(false)
            }
            _ => {
                return Err(unsupported(&format!(
                    "storage setting '{key}' needs a value"
                )));
            }
        };
        settings.push((key, value));
        match words.next() {
            Some(Token::Comma) => {}
            Some(Token::RParen) => break,
            _ => return Err(unsupported("storage settings end with ')'")),
        }
    }
    NamespaceStorage::from_settings(settings.iter().map(|(key, value)| (key.as_str(), *value)))
        .map_err(FrontendError::Message)
}

/// The settings `storage` names, as a statement spells them, after `lead`;
/// empty when it names none.
fn storage_text(lead: &str, storage: &coordinode_core::namespace::NamespaceStorage) -> String {
    let mut parts = Vec::new();
    if let Some(codec) = storage.compression {
        parts.push(format!("compression: '{codec}'"));
    }
    if let Some(codec) = storage.cold_compression {
        parts.push(format!("cold_compression: '{codec}'"));
    }
    if let Some(on) = storage.dictionaries {
        parts.push(format!("dictionaries: {on}"));
    }
    if parts.is_empty() {
        return String::new();
    }
    format!("{lead}({})", parts.join(", "))
}

/// Nothing but an optional `;` after a namespace statement.
fn end_of_statement<'a>(words: &mut impl Iterator<Item = &'a Token>) -> Result<(), FrontendError> {
    match words.next() {
        None | Some(Token::EOF) => Ok(()),
        Some(Token::SemiColon) if matches!(words.next(), None | Some(Token::EOF)) => Ok(()),
        Some(other) => Err(unsupported(&format!(
            "`{other}` after a namespace statement"
        ))),
    }
}

/// `e`, met parsing `text`. A statement nested past the limit is refused for
/// its size, not its syntax. The parser names the place only in its message,
/// so the span is the whole text.
fn sql_err(e: sqlparser::parser::ParserError, text: &str) -> FrontendError {
    let message = format!("SQL parse error: {e}");
    if matches!(e, sqlparser::parser::ParserError::RecursionLimitExceeded) {
        return FrontendError::Message(message);
    }
    syntax_err(message, 1, 1, text)
}

/// SQL text that does not parse, wrong at `line` and `col` of `text`.
fn syntax_err(message: String, line: usize, col: usize, text: &str) -> FrontendError {
    FrontendError::Parse(ParseError::Syntax {
        message,
        span: ErrorSpan {
            start: 0,
            end: text.len(),
            line,
            col,
        },
    })
}

fn unsupported(what: &str) -> FrontendError {
    FrontendError::Message(format!("unsupported SQL: {what}"))
}

/// Lower a single SQL statement into the neutral operator tree.
fn lower_statement(statement: &Statement) -> Result<LogicalOp, FrontendError> {
    match statement {
        Statement::Query(query) => lower_select(query),
        Statement::Insert(insert) => lower_insert(insert),
        Statement::Update(update) => lower_update(
            &update.table,
            &update.assignments,
            update.selection.as_ref(),
        ),
        Statement::Delete(delete) => lower_delete(delete),
        Statement::CreateTable(create) => lower_create_table(create),
        Statement::Drop {
            object_type, names, ..
        } => lower_drop_table(*object_type, names),
        other => Err(unsupported(&format!(
            "statement `{}`",
            first_word(&other.to_string())
        ))),
    }
}

/// The base type token of a SQL data type, uppercased and stripped of any
/// length / precision suffix — `VARCHAR(255)` -> `VARCHAR`, `BIGINT` -> `BIGINT`
/// — so it matches the executor's type resolver.
fn base_type_name(data_type: &DataType) -> String {
    data_type
        .to_string()
        .split(['(', ' '])
        .next()
        .unwrap_or("")
        .to_ascii_uppercase()
}

/// `CREATE TABLE <name> (<col> <type> [PRIMARY KEY] [NOT NULL] [UNIQUE], ...
/// [, PRIMARY KEY (<cols>)])` -> [`LogicalOp::CreateTable`].
///
/// The primary key may be a column option or a table-level constraint; both are
/// collected. SQL has no `STORAGE ROW | COLUMNAR` clause, so a table created via
/// SQL is row-storage; columnar tables are declared through the Cypher DDL.
fn lower_create_table(create: &SqlCreateTable) -> Result<LogicalOp, FrontendError> {
    let name = object_name_string(&create.name);
    let mut columns = Vec::with_capacity(create.columns.len());
    let mut primary_key: Vec<String> = Vec::new();
    for col in &create.columns {
        let col_name = col.name.value.clone();
        let mut not_null = false;
        let mut unique = false;
        for opt in &col.options {
            match &opt.option {
                ColumnOption::NotNull => not_null = true,
                ColumnOption::PrimaryKey(_) => {
                    not_null = true;
                    if !primary_key.contains(&col_name) {
                        primary_key.push(col_name.clone());
                    }
                }
                ColumnOption::Unique(_) => unique = true,
                _ => {}
            }
        }
        columns.push(crate::plan::TableColumn {
            name: col_name,
            type_name: base_type_name(&col.data_type),
            not_null,
            unique,
        });
    }
    for constraint in &create.constraints {
        if let TableConstraint::PrimaryKey(pk) = constraint {
            for index_column in &pk.columns {
                // The parser models a key column as an ordered expression; a
                // primary key here names plain columns only.
                let SqlExpr::Identifier(ident) = &index_column.column.expr else {
                    return Err(unsupported("PRIMARY KEY over an expression"));
                };
                if !primary_key.contains(&ident.value) {
                    primary_key.push(ident.value.clone());
                }
            }
        }
    }
    // Without a PRIMARY KEY the table is keyed by row id.
    Ok(LogicalOp::CreateTable {
        name,
        columns,
        primary_key,
        columnar: false,
    })
}

/// `DROP TABLE <name>` -> [`LogicalOp::DropTable`]. Only a single table object is
/// supported (not VIEW / SCHEMA / multi-object drops).
fn lower_drop_table(
    object_type: ObjectType,
    names: &[ObjectName],
) -> Result<LogicalOp, FrontendError> {
    if object_type != ObjectType::Table {
        return Err(unsupported("only DROP TABLE is supported"));
    }
    let [name] = names else {
        return Err(unsupported("DROP TABLE supports exactly one table"));
    };
    Ok(LogicalOp::DropTable {
        name: object_name_string(name),
    })
}

/// Extract `(label, bound variable)` from a single (join-free) table relation.
fn table_label_and_var(
    table: &sqlparser::ast::TableWithJoins,
) -> Result<(String, String), FrontendError> {
    if !table.joins.is_empty() {
        return Err(unsupported("joins are not supported yet"));
    }
    let TableFactor::Table { name, alias, .. } = &table.relation else {
        return Err(unsupported("only a named table is supported"));
    };
    let label = object_name_string(name);
    let var = alias
        .as_ref()
        .map(|a| a.name.value.clone())
        .unwrap_or_else(|| label.clone());
    Ok((label, var))
}

/// `UPDATE <table> SET <col = expr>, ... [WHERE <pred>]` ->
/// NodeScan [-> Filter] -> Update.
fn lower_update(
    table: &sqlparser::ast::TableWithJoins,
    assignments: &[sqlparser::ast::Assignment],
    selection: Option<&SqlExpr>,
) -> Result<LogicalOp, FrontendError> {
    let (label, var) = table_label_and_var(table)?;
    let scan = LogicalOp::NodeScan {
        variable: var.clone(),
        labels: vec![label],
        property_filters: Vec::new(),
    };
    let filtered = match selection {
        Some(pred) => LogicalOp::Filter {
            input: Box::new(scan),
            predicate: lower_expr(pred, &var)?,
        },
        None => scan,
    };
    let mut items = Vec::with_capacity(assignments.len());
    for a in assignments {
        let property = assignment_column(&a.target)?;
        items.push(SetItem::Property {
            variable: var.clone(),
            property,
            expr: lower_expr(&a.value, &var)?,
        });
    }
    Ok(LogicalOp::Update {
        input: Box::new(filtered),
        items,
        violation_mode: ViolationMode::Fail,
        nodes: crate::plan::origin::NodeNames::default(),
    })
}

/// `DELETE FROM <table> [WHERE <pred>]` -> NodeScan [-> Filter] -> Delete.
fn lower_delete(delete: &sqlparser::ast::Delete) -> Result<LogicalOp, FrontendError> {
    let tables = match &delete.from {
        sqlparser::ast::FromTable::WithFromKeyword(t)
        | sqlparser::ast::FromTable::WithoutKeyword(t) => t,
    };
    let [table] = tables.as_slice() else {
        return Err(unsupported("DELETE must target exactly one table"));
    };
    let (label, var) = table_label_and_var(table)?;
    let scan = LogicalOp::NodeScan {
        variable: var.clone(),
        labels: vec![label],
        property_filters: Vec::new(),
    };
    let filtered = match &delete.selection {
        Some(pred) => LogicalOp::Filter {
            input: Box::new(scan),
            predicate: lower_expr(pred, &var)?,
        },
        None => scan,
    };
    Ok(LogicalOp::Delete {
        input: Box::new(filtered),
        variables: vec![var],
        detach: true,
        nodes: crate::plan::origin::NodeNames::default(),
    })
}

/// The column name targeted by a SQL `SET <col> = ...` assignment.
fn assignment_column(target: &sqlparser::ast::AssignmentTarget) -> Result<String, FrontendError> {
    match target {
        sqlparser::ast::AssignmentTarget::ColumnName(name) => name
            .0
            .last()
            .and_then(|part| part.as_ident())
            .map(|ident| ident.value.clone())
            .ok_or_else(|| unsupported("assignment target is not a column name")),
        other => Err(unsupported(&format!("assignment target `{other}`"))),
    }
}

/// `SELECT <cols> FROM <table> [WHERE <pred>]` -> NodeScan [-> Filter] -> Project.
fn lower_select(query: &SqlQuery) -> Result<LogicalOp, FrontendError> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Err(unsupported("only plain SELECT bodies are supported"));
    };
    if select.from.len() != 1 || !select.from[0].joins.is_empty() {
        return Err(unsupported(
            "SELECT must read exactly one table (no joins yet)",
        ));
    }
    let TableFactor::Table { name, alias, .. } = &select.from[0].relation else {
        return Err(unsupported("only a named table is supported in FROM"));
    };
    let label = object_name_string(name);
    // The bound row variable: the table alias if given, else the table name.
    let var = alias
        .as_ref()
        .map(|a| a.name.value.clone())
        .unwrap_or_else(|| label.clone());

    let scan = LogicalOp::NodeScan {
        variable: var.clone(),
        labels: vec![label],
        property_filters: Vec::new(),
    };

    let filtered = match &select.selection {
        Some(pred) => LogicalOp::Filter {
            input: Box::new(scan),
            predicate: lower_expr(pred, &var)?,
        },
        None => scan,
    };

    let items = lower_projection(&select.projection, &var)?;
    Ok(LogicalOp::Project {
        input: Box::new(filtered),
        items,
        distinct: select.distinct.is_some(),
        asked_revisions: None,
    })
}

/// Lower the SELECT list. `*` projects the bound variable; `col [AS alias]`
/// projects `var.col`.
fn lower_projection(items: &[SelectItem], var: &str) -> Result<Vec<ProjectItem>, FrontendError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            SelectItem::Wildcard(_) => {
                out.push(ProjectItem {
                    alias: Some(var.to_string()),
                    expr: Expr::Variable(var.to_string()),
                    kinds: None,
                    slot: None,
                });
            }
            SelectItem::UnnamedExpr(expr) => {
                let alias = default_alias(expr);
                out.push(ProjectItem {
                    alias,
                    expr: lower_expr(expr, var)?,
                    kinds: None,
                    slot: None,
                });
            }
            SelectItem::ExprWithAlias { expr, alias } => out.push(ProjectItem {
                alias: Some(alias.value.clone()),
                expr: lower_expr(expr, var)?,
                kinds: None,
                slot: None,
            }),
            SelectItem::QualifiedWildcard(..) => {
                return Err(unsupported("qualified wildcard in SELECT"));
            }
            SelectItem::ExprWithAliases { .. } => {
                return Err(unsupported("several aliases for one SELECT expression"));
            }
        }
    }
    Ok(out)
}

/// `INSERT INTO <table> (<cols>) VALUES (...)` -> CreateNode per row.
fn lower_insert(insert: &Insert) -> Result<LogicalOp, FrontendError> {
    let sqlparser::ast::TableObject::TableName(table_name) = &insert.table else {
        return Err(unsupported("INSERT into a table function"));
    };
    let label = object_name_string(table_name);
    // A column is a (possibly qualified) name; the property is its last part.
    let columns: Vec<String> = insert
        .columns
        .iter()
        .map(|column| {
            column
                .0
                .last()
                .and_then(|part| part.as_ident())
                .map(|ident| ident.value.clone())
                .ok_or_else(|| unsupported("INSERT column is not a plain name"))
        })
        .collect::<Result<_, _>>()?;
    if columns.is_empty() {
        return Err(unsupported("INSERT requires an explicit column list"));
    }
    let Some(source) = &insert.source else {
        return Err(unsupported("INSERT requires a VALUES source"));
    };
    let SetExpr::Values(values) = source.body.as_ref() else {
        return Err(unsupported("only INSERT ... VALUES is supported"));
    };

    // A single CreateNode chains rows through `input`; the executor materialises
    // one node per input row, so build a left-deep chain of CreateNode ops, each
    // contributing its row's properties. For the common single-row INSERT this
    // is one CreateNode over Empty.
    let mut current: Option<LogicalOp> = None;
    for row in &values.rows {
        if row.len() != columns.len() {
            return Err(unsupported(
                "INSERT VALUES row arity must match the column list",
            ));
        }
        let mut properties = Vec::with_capacity(columns.len());
        for (col, val) in columns.iter().zip(row.iter()) {
            properties.push((col.clone(), lower_value_expr(val)?));
        }
        let node = LogicalOp::CreateNode {
            input: current.take().map(Box::new),
            variable: None,
            labels: vec![label.clone()],
            properties,
        };
        current = Some(node);
    }
    current.ok_or_else(|| unsupported("INSERT requires at least one VALUES row"))
}

/// Lower a SQL scalar expression to the neutral IR. `var` is the bound row
/// variable, so a bare column identifier becomes `var.column`.
fn lower_expr(expr: &SqlExpr, var: &str) -> Result<Expr, FrontendError> {
    match expr {
        SqlExpr::Identifier(ident) => Ok(Expr::Property {
            base: Box::new(Expr::Variable(var.to_string())),
            key: ident.value.clone(),
        }),
        SqlExpr::CompoundIdentifier(parts) if parts.len() == 2 => Ok(Expr::Property {
            base: Box::new(Expr::Variable(parts[0].value.clone())),
            key: parts[1].value.clone(),
        }),
        SqlExpr::Value(v) => lower_sql_value(v),
        SqlExpr::Nested(inner) => lower_expr(inner, var),
        SqlExpr::BinaryOp { left, op, right } => {
            let op = lower_binop(op)?;
            Ok(Expr::Binary {
                left: Box::new(lower_expr(left, var)?),
                op,
                right: Box::new(lower_expr(right, var)?),
            })
        }
        other => Err(unsupported(&format!("expression `{other}`"))),
    }
}

/// Lower a value-position SQL expression (INSERT VALUES), which must be a
/// literal (no row variable in scope).
fn lower_value_expr(expr: &SqlExpr) -> Result<Expr, FrontendError> {
    match expr {
        SqlExpr::Value(v) => lower_sql_value(v),
        SqlExpr::UnaryOp {
            op: sqlparser::ast::UnaryOperator::Minus,
            expr,
        } => match lower_value_expr(expr)? {
            Expr::Literal(Value::Int(n)) => Ok(Expr::Literal(Value::Int(-n))),
            Expr::Literal(Value::Float(f)) => Ok(Expr::Literal(Value::Float(-f))),
            _ => Err(unsupported("negation of a non-numeric literal")),
        },
        other => Err(unsupported(&format!("VALUES expression `{other}`"))),
    }
}

fn lower_sql_value(v: &SqlValue) -> Result<Expr, FrontendError> {
    let value = match v {
        SqlValue::Number(n, _) => {
            if let Ok(i) = n.parse::<i64>() {
                Value::Int(i)
            } else if let Ok(f) = n.parse::<f64>() {
                Value::Float(f)
            } else {
                return Err(unsupported(&format!("numeric literal `{n}`")));
            }
        }
        SqlValue::SingleQuotedString(s) | SqlValue::DoubleQuotedString(s) => {
            Value::String(s.clone())
        }
        SqlValue::Boolean(b) => Value::Bool(*b),
        SqlValue::Null => Value::Null,
        other => return Err(unsupported(&format!("literal `{other}`"))),
    };
    Ok(Expr::Literal(value))
}

fn lower_binop(op: &sqlparser::ast::BinaryOperator) -> Result<BinOp, FrontendError> {
    use sqlparser::ast::BinaryOperator as S;
    Ok(match op {
        S::Plus => BinOp::Add,
        S::Minus => BinOp::Sub,
        S::Multiply => BinOp::Mul,
        S::Divide => BinOp::Div,
        S::Modulo => BinOp::Modulo,
        S::Eq => BinOp::Eq,
        S::NotEq => BinOp::Neq,
        S::Lt => BinOp::Lt,
        S::LtEq => BinOp::Lte,
        S::Gt => BinOp::Gt,
        S::GtEq => BinOp::Gte,
        S::And => BinOp::And,
        S::Or => BinOp::Or,
        other => return Err(unsupported(&format!("operator `{other}`"))),
    })
}

/// Default column alias for an unaliased projection: a bare column keeps its
/// name; anything else gets no alias (the executor falls back to a positional
/// name).
fn default_alias(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Identifier(ident) => Some(ident.value.clone()),
        SqlExpr::CompoundIdentifier(parts) => parts.last().map(|p| p.value.clone()),
        _ => None,
    }
}

fn object_name_string(name: &sqlparser::ast::ObjectName) -> String {
    name.0
        .iter()
        // A part is an identifier in every dialect we parse; the function form
        // (`IDENTIFIER('x')`) belongs to dialects we do not, and renders as
        // written so it names nothing rather than something else.
        .map(|part| {
            part.as_ident()
                .map_or_else(|| part.to_string(), |ident| ident.value.clone())
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn first_word(s: &str) -> String {
    s.split_whitespace().next().unwrap_or("?").to_string()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
