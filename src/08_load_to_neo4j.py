# unchanged header/docs...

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

def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def cypher_escape_string(s: str) -> str:
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'

def cypher_value(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if is_number(v):
        return str(v)
    if isinstance(v, (list, dict)):
        return cypher_escape_string(json.dumps(v, ensure_ascii=False))
    return cypher_escape_string(str(v))

_PROP_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
def prop_key(k: str) -> str:
    return k if _PROP_KEY_RE.match(k or "") else f"`{k}`"

def read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except Exception as e:
                    yield {"_parse_error": str(e), "_raw": line}

def generate_cypher_entities(entities: List[Dict[str, Any]]) -> str:
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for e in entities:
        if e.get("_parse_error"): continue
        label = e.get("type")
        if not label or not e.get("id"): continue
        by_label.setdefault(label, []).append(e)

    lines: List[str] = []
    lines.append("BEGIN;")
    for label in sorted(by_label.keys()):
        lines.append(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{label}`) REQUIRE n.id IS UNIQUE;")
    for label, rows in by_label.items():
        for e in rows:
            sets = []
            for k, v in e.items():
                if k in ("type", "id") or k.startswith("_") or v is None: continue
                sets.append(f"n.{prop_key(k)} = {cypher_value(v)}")
            set_clause = (" SET " + ", ".join(sets)) if sets else ""
            lines.append(f"MERGE (n:`{label}` {{id: {cypher_value(e['id'])}}}){set_clause};")
    lines.append("COMMIT;")
    return "\n".join(lines)

def _extract_endpoint_id(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        if "id" in val and isinstance(val["id"], (str, int, float)):
            return str(val["id"])
        if "value" in val:
            return str(val["value"])
        if "match" in val and isinstance(val["match"], dict) and "id" in val["match"]:
            return str(val["match"]["id"])
    return ""

def generate_cypher_relations(relations: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("BEGIN;")
    for r in relations:
        if r.get("_parse_error"): continue
        rtype = r.get("type")
        if not rtype: continue

        # >>> accept either src/dst or from/to <<<
        src_id = _extract_endpoint_id(r.get("src") or r.get("from"))
        dst_id = _extract_endpoint_id(r.get("dst") or r.get("to"))
        if not src_id or not dst_id: continue

        props = []
        for k, v in r.items():
            if k in ("type", "from", "to", "src", "dst") or k.startswith("_"): continue
            if v is None: continue
            props.append(f"rel.{prop_key(k)} = {cypher_value(v)}")
        set_clause = " SET " + ", ".join(props) if props else ""
        lines.append(
            f"MATCH (a {{id: {cypher_value(src_id)}}}), (b {{id: {cypher_value(dst_id)}}}) "
            f"MERGE (a)-[rel:`{rtype}`]->(b){set_clause};"
        )
    lines.append("COMMIT;")
    return "\n".join(lines)

# ...main() unchanged from your v1.0...
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    entities = list(read_jsonl(ENT_PATH))
    relations = list(read_jsonl(REL_PATH))

    ent_cypher = generate_cypher_entities(entities)
    rel_cypher = generate_cypher_relations(relations)

    ent_out = CYPHER_DIR / "load_entities.cypher"
    rel_out = CYPHER_DIR / "load_relations.cypher"
    ent_out.write_text(ent_cypher, encoding="utf-8")
    rel_out.write_text(rel_cypher, encoding="utf-8")
    print("[ok] wrote:", ent_out)
    print("[ok] wrote:", rel_out)

    if args.apply:
        from neo4j import GraphDatabase
        uri = os.getenv("NEO4J_URI"); user = os.getenv("NEO4J_USER"); pwd = os.getenv("NEO4J_PASSWORD")
        if not (uri and user and pwd):
            raise RuntimeError("Missing NEO4J_URI/USER/PASSWORD for --apply")
        driver = GraphDatabase.driver(uri, auth=(user, pwd))
        for stmt in [s.strip() for s in ent_cypher.split(";") if s.strip()]:
            driver.session().run(stmt)
        for stmt in [s.strip() for s in rel_cypher.split(";") if s.strip()]:
            driver.session().run(stmt)
        driver.close()
        print("[ok] applied.")
