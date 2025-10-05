"""
08_load_to_neo4j.py
Build Cypher scripts (and optionally apply) for loading entities & relations.

Reads:
  outputs/kg-jsonl/entities.jsonl
  outputs/kg-jsonl/relations.jsonl

Writes:
  outputs/cypher/load_entities.cypher
  outputs/cypher/load_relations.cypher

Optional apply (direct load via Bolt):
  python src/08_load_to_neo4j.py --apply
  # requires env: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
"""
from pathlib import Path
import json
import argparse
import os
import re
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
KG_DIR = OUT_DIR / "kg-jsonl"
CYPHER_DIR = OUT_DIR / "cypher"
CYPHER_DIR.mkdir(parents=True, exist_ok=True)

ENT_PATH = KG_DIR / "entities.jsonl"
REL_PATH = KG_DIR / "relations.jsonl"


# ---------- helpers ----------

def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def cypher_escape_string(s: str) -> str:
    # Escape backslashes and quotes
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'

def cypher_value(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if is_number(v):
        return str(v)
    if isinstance(v, (list, dict)):
        # store complex types as JSON string
        return cypher_escape_string(json.dumps(v, ensure_ascii=False))
    # default: string
    return cypher_escape_string(str(v))

_PROP_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
def prop_key(k: str) -> str:
    return k if _PROP_KEY_RE.match(k or "") else f"`{k}`"

def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as e:
                yield {"_parse_error": str(e), "_raw": line}


# ---------- build entities cypher ----------

def generate_cypher_entities(entities: List[Dict[str, Any]]) -> str:
    # group by label (type)
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for e in entities:
        if e.get("_parse_error"):
            continue
        label = e.get("type")
        if not label:
            # skip if no type
            continue
        if "id" not in e or e["id"] in (None, ""):
            # skip if no id
            continue
        by_label.setdefault(label, []).append(e)

    lines: List[str] = []
    lines.append("BEGIN;")

    # constraints per label
    for label in sorted(by_label.keys()):
        lines.append(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{label}`) REQUIRE n.id IS UNIQUE;")

    # MERGE nodes and SET props
    for label, rows in by_label.items():
        for e in rows:
            node_id = cypher_value(e["id"])
            # prepare properties except 'type' and 'id'
            sets = []
            for k, v in e.items():
                if k in ("type", "id") or k.startswith("_"):
                    continue
                if v is None:
                    continue
                sets.append(f"n.{prop_key(k)} = {cypher_value(v)}")
            set_clause = ""
            if sets:
                set_clause = " SET " + ", ".join(sets)
            lines.append(f"MERGE (n:`{label}` {{id: {node_id}}}){set_clause};")

    lines.append("COMMIT;")
    return "\n".join(lines)


# ---------- build relations cypher ----------

def _extract_endpoint_id(val: Any) -> str:
    """
    Accept either a simple string id or a dict-like endpoint:
      "from": "rec_001"
      or
      "from": {"id": "rec_001"} / {"key":"id","value":"rec_001"} / {"match":{"id":"rec_001"}}
    """
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        if "id" in val and isinstance(val["id"], (str, int, float)):
            return str(val["id"])
        if "value" in val:
            return str(val["value"])
        if "match" in val and isinstance(val["match"], dict) and "id" in val["match"]:
            return str(val["match"]["id"])
    return ""  # unknown shape

def generate_cypher_relations(relations: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("BEGIN;")

    for r in relations:
        if r.get("_parse_error"):
            continue
        rtype = r.get("type")
        if not rtype:
            continue

        src_id = _extract_endpoint_id(r.get("from"))
        dst_id = _extract_endpoint_id(r.get("to"))
        if not src_id or not dst_id:
            # skip malformed relation
            continue

        props = []
        for k, v in r.items():
            if k in ("type", "from", "to") or k.startswith("_"):
                continue
            if v is None:
                continue
            props.append(f"rel.{prop_key(k)} = {cypher_value(v)}")
        set_clause = " SET " + ", ".join(props) if props else ""

        # We don't rely on labels when matching endpoints—ids should be unique across labels.
        lines.append(
            f"MATCH (a {{id: {cypher_value(src_id)}}}), (b {{id: {cypher_value(dst_id)}}}) "
            f"MERGE (a)-[rel:`{rtype}`]->(b){set_clause};"
        )

    lines.append("COMMIT;")
    return "\n".join(lines)


# ---------- optional apply via Bolt ----------

def apply_to_neo4j(cypher_text: str):
    """
    Apply a cypher script (semi-colon separated statements) using the official Neo4j driver.
    Requires env: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
    """
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    pwd = os.getenv("NEO4J_PASSWORD")
    if not (uri and user and pwd):
        raise RuntimeError("Missing NEO4J_URI/USER/PASSWORD environment variables for --apply")

    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    statements = [s.strip() for s in cypher_text.split(";") if s.strip()]
    with driver.session() as session:
        for stmt in statements:
            session.run(stmt)
    driver.close()


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Apply directly to Neo4j (requires env vars)")
    args = parser.parse_args()

    # read inputs
    entities = list(read_jsonl(ENT_PATH))
    relations = list(read_jsonl(REL_PATH))

    # write cypher files
    ent_cypher = generate_cypher_entities(entities)
    rel_cypher = generate_cypher_relations(relations)

    ent_out = CYPHER_DIR / "load_entities.cypher"
    rel_out = CYPHER_DIR / "load_relations.cypher"
    ent_out.write_text(ent_cypher, encoding="utf-8")
    rel_out.write_text(rel_cypher, encoding="utf-8")

    print("[ok] wrote:", ent_out)
    print("[ok] wrote:", rel_out)

    if args.apply:
        print("[info] applying entities...")
        apply_to_neo4j(ent_cypher)
        print("[info] applying relations...")
        apply_to_neo4j(rel_cypher)
        print("[ok] applied.")

if __name__ == "__main__":
    main()
