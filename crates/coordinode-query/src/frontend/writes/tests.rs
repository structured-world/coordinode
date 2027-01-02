use super::is_write;
// ── is_write ─────────────────────────────────────────────────────────────

/// Pure read queries (MATCH/RETURN) must NOT be classified as writes.
#[test]
fn is_write_read_only_queries() -> Result<(), crate::cypher::ParseError> {
    let read_queries = [
        "MATCH (n) RETURN n",
        "MATCH (n:Person) WHERE n.age > 18 RETURN n.name",
        "MATCH (a)-[:KNOWS]->(b) RETURN a, b",
    ];
    for q in &read_queries {
        let ast = crate::cypher::parse(q)?;
        assert!(
            !is_write(&ast, |_| false),
            "MATCH query must NOT be write: {q}"
        );
    }
    Ok(())
}

/// CREATE, MERGE, SET, DELETE, REMOVE must all be classified as writes.
#[test]
fn is_write_mutating_clauses() -> Result<(), crate::cypher::ParseError> {
    let write_queries = [
        "CREATE (n:Person {name: 'Alice'})",
        "MERGE (n:Person {id: 1})",
        "MATCH (n) SET n.x = 1",
        "MATCH (n) DELETE n",
        "MATCH (n) REMOVE n.x",
    ];
    for q in &write_queries {
        let ast = crate::cypher::parse(q)?;
        assert!(
            is_write(&ast, |_| false),
            "mutating query must be write: {q}"
        );
    }
    Ok(())
}

/// DDL statements (CREATE/DROP INDEX, ALTER LABEL) must be classified as writes.
#[test]
fn is_write_ddl_clauses() -> Result<(), crate::cypher::ParseError> {
    let ddl_queries = [
        "CREATE TEXT INDEX article_body ON :Article(body)",
        "DROP TEXT INDEX article_body",
        "CREATE INDEX email_idx ON :User(email)",
        "DROP INDEX email_idx",
        "CREATE VECTOR INDEX emb_idx ON :Doc(embedding) OPTIONS {metric: \"cosine\"}",
        "DROP VECTOR INDEX emb_idx",
        "ALTER LABEL User SET SCHEMA VALIDATED",
    ];
    for q in &ddl_queries {
        let ast = crate::cypher::parse(q)?;
        assert!(is_write(&ast, |_| false), "DDL query must be write: {q}");
    }
    Ok(())
}

/// MATCH followed by a write clause must be classified as a write.
#[test]
fn is_write_match_then_write() -> Result<(), crate::cypher::ParseError> {
    let queries = [
        "MATCH (n:Person {id: 1}) SET n.updated = true",
        "MATCH (n) WHERE n.active = false DELETE n",
        "MATCH (a), (b) MERGE (a)-[:KNOWS]->(b)",
    ];
    for q in &queries {
        let ast = crate::cypher::parse(q)?;
        assert!(
            is_write(&ast, |_| false),
            "MATCH+write must be classified as write: {q}"
        );
    }
    Ok(())
}

/// A CALL is a write exactly when its procedure writes, wherever the CALL
/// sits: alone, after other clauses, or inside a subquery.
#[test]
fn is_write_follows_the_called_procedure() -> Result<(), crate::cypher::ParseError> {
    let writes = |name: &str| name == "app.write";
    for q in [
        "CALL app.write()",
        "UNWIND [1] AS x CALL app.write() YIELD y RETURN y",
        "MATCH (n) CALL { CALL app.write() YIELD y RETURN y } RETURN n",
    ] {
        let ast = crate::cypher::parse(q)?;
        assert!(is_write(&ast, writes), "{q}");
    }
    let ast = crate::cypher::parse("CALL app.read() YIELD y RETURN y")?;
    assert!(!is_write(&ast, writes));
    Ok(())
}

#[test]
fn reindex_changes_the_catalog() -> Result<(), crate::cypher::ParseError> {
    // Rebuilding an index changes the catalog even if no data rows change.
    let q = crate::cypher::parse("REINDEX user_email ON :User")?;
    assert!(is_write(&q, |_| false), "a rebuild writes the catalog");
    Ok(())
}
