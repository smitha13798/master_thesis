"""
07_build_kg_jsonl.py
Merge rule-based and LLM outputs, validate against schema, and write merged files.
Reads:
  outputs/kg-jsonl/entities.jsonl           (from 04 rules)
  outputs/kg-jsonl/llm_entities.jsonl       (from 05 LLM)
  outputs/kg-jsonl/relations.jsonl          (from 04 rules)
  outputs/kg-jsonl/llm_relations.jsonl      (from 05 LLM)
  config/schema.json
Writes:
  outputs/kg-jsonl/entities_merged.jsonl
  outputs/kg-jsonl/relations_merged.jsonl
  (and overwrites entities.jsonl / relations.jsonl with merged, for downstream steps)
"""
import json
from pathlib import Path
from typing import Dict, Any, Iterable, Set, Tuple
from _helpers import OUTPUT_DIR, CONFIG_DIR, load_json, read_jsonl, write_jsonl

def load_optional(path: Path):
    return list(read_jsonl(path)) if path.exists() else []

def validate_entities(entities, schema):
    allowed = set(schema["entities"].keys())
    valid, dropped = [], []
    for e in entities:
        t = e.get("type")
        if t not in allowed:
            dropped.append(("label", e))
            continue
        req = schema["entities"][t]["required"]
        if any(k not in e or e.get(k) in (None, "") for k in req):
            # minimally allow if 'id' and 'type' exist; let loader fill later
            pass
        valid.append(e)
    return valid, dropped

def validate_relations(relations, schema):
    allowed = set(schema["validation"]["allowed_relationships"])
    valid, dropped = [], []
    for r in relations:
        t = r.get("type")
        if t not in allowed:
            dropped.append(("rtype", r))
            continue
        # keep lightweight; endpoints will be resolved later (08 loader will MERGE nodes)
        valid.append(r)
    return valid, dropped

def dedupe_exact(items):
    seen: Set[str] = set()
    out = []
    for obj in items:
        key = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        out.append(obj)
    return out

def main():
    schema = load_json(CONFIG_DIR / "schema.json")
    ent_rule = load_optional(OUTPUT_DIR / "kg-jsonl" / "entities.jsonl")
    ent_llm  = load_optional(OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl")
    rel_rule = load_optional(OUTPUT_DIR / "kg-jsonl" / "relations.jsonl")
    rel_llm  = load_optional(OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl")

    entities = dedupe_exact(ent_rule + ent_llm)
    relations = dedupe_exact(rel_rule + rel_llm)

    entities, dropped_e = validate_entities(entities, schema)
    relations, dropped_r = validate_relations(relations, schema)

    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities_merged.jsonl", entities)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "relations_merged.jsonl", relations)

    # Overwrite canonical files for downstream steps (normalize + load)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities.jsonl", entities)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "relations.jsonl", relations)

    print("[ok] merged entities:", len(entities), "  relations:", len(relations))
    if dropped_e or dropped_r:
        print("[warn] dropped due to validation:", len(dropped_e), "entities,", len(dropped_r), "relations")

if __name__ == "__main__":
    main()
