"""
Produce a verification report and a few saved queries for Neo4j Browser.
Writes: outputs/reports/verification.txt and outputs/cypher/verify.cypher
"""
from _helpers import OUTPUT_DIR, write_jsonl
from pathlib import Path

def main():
    report = OUTPUT_DIR / "reports" / "verification.txt"
    cy = OUTPUT_DIR / "cypher" / "verify.cypher"
    report.parent.mkdir(parents=True, exist_ok=True)

    content = [
        "// counts",
        "MATCH (n) RETURN labels(n) AS labels, count(*) AS count;",
        "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS count;",
        "",
        "// orphans",
        "MATCH (n) WHERE size((n)--()) = 0 RETURN labels(n), n LIMIT 50;",
        "",
        "// domain checks",
        "MATCH (r:Recommendation)-[:TARGETS]->(t:Target) WHERE t.metric='HbA1c' RETURN r,t LIMIT 10;",
        "MATCH (t:Target) WHERE t.metric CONTAINS 'SMBG' RETURN t LIMIT 20;",
    ]
    Path(cy).write_text("\n".join(content), encoding="utf-8")

    Path(report).write_text(
        "Run the Cypher in outputs/cypher/verify.cypher inside Neo4j Browser.\n"
        "Start with small LIMITs for readable graphs.\n", encoding="utf-8"
    )
    print("[ok] Wrote:", report)
    print("[ok] Wrote:", cy)

if __name__ == "__main__":
    main()
