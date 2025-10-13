"""
07_build_kg_jsonl.py (v1.1)
---------------------------
Build final KG JSONL from normalized entities/relations with pragmatic validation,
better logging, and correct input defaults.

Inputs (prefers normalized, falls back to base):
  outputs/kg-jsonl/entities_normalized.jsonl  (fallback: entities.jsonl)
  outputs/kg-jsonl/relations_normalized.jsonl (fallback: relations.jsonl)
  config/schema.json

Outputs:
  outputs/kg-jsonl/entities.jsonl
  outputs/kg-jsonl/relations.jsonl
  outputs/reports/07_validation_report.txt
"""

from pathlib import Path
import json
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional

from _helpers import OUTPUT_DIR, CONFIG_DIR, read_jsonl, write_jsonl, load_json, short

KG_DIR = OUTPUT_DIR / "kg-jsonl"
REPORTS_DIR = OUTPUT_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- tiny utils ----------
def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def norm_text(s: Optional[str]) -> str:
    return (" ".join(str(s).split())).strip() if s is not None else ""

def ok(s: Optional[str]) -> bool:
    return bool(norm_text(s))

def load_inputs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ent_norm = KG_DIR / "entities_normalized.jsonl"
    rel_norm = KG_DIR / "relations_normalized.jsonl"
    ent_base = KG_DIR / "entities.jsonl"
    rel_base = KG_DIR / "relations.jsonl"

    if ent_norm.exists() and rel_norm.exists():
        ents = list(read_jsonl(ent_norm))
        rels = list(read_jsonl(rel_norm))
    else:
        ents = list(read_jsonl(ent_base))
        rels = list(read_jsonl(rel_base))
    return ents, rels

# ---------- validators (pragmatic) ----------
def valid_condition(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("name")):
        return False, "Condition.name missing"
    return True, ""

def valid_test(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("name")):
        return False, "Test.name missing"
    return True, ""

def valid_diagcrit(e: Dict[str, Any]) -> Tuple[bool, str]:
    # Needs condition, test, units, and at least one threshold side
    if not ok(e.get("condition")): return False, "DiagnosticCriterion.condition missing"
    if not ok(e.get("test")): return False, "DiagnosticCriterion.test missing"
    if not ok(e.get("units")): return False, "DiagnosticCriterion.units missing"
    left_ok = (e.get("cutpoint_min") is not None and ok(e.get("comparator_min")))
    right_ok = (e.get("cutpoint_max") is not None and ok(e.get("comparator_max")))
    if not (left_ok or right_ok):
        return False, "DiagnosticCriterion missing thresholds"
    return True, ""

def valid_target(e: Dict[str, Any]) -> Tuple[bool, str]:
    # Needs units and either numeric range OR comparator/value
    if not ok(e.get("metric")): return False, "GlycaemicTarget.metric missing"
    if not ok(e.get("units")): return False, "GlycaemicTarget.units missing"
    range_ok = (e.get("lb") is not None and e.get("ub") is not None and is_num(e["lb"]) and is_num(e["ub"]))
    cmp_ok   = (ok(e.get("op")) and (e.get("value") is not None) and is_num(e["value"]))
    if not (range_ok or cmp_ok):
        return False, "GlycaemicTarget requires (lb&ub) or (op&value)"
    return True, ""

def valid_requirement(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("name")): return False, "TestRequirement.name missing"
    if not ok(e.get("value")): return False, "TestRequirement.value missing"
    return True, ""

def valid_monitoring(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("parameter")): return False, "MonitoringProtocol.parameter missing"
    # value_text can be empty; units optional
    return True, ""

def valid_treatment(e: Dict[str, Any]) -> Tuple[bool, str]:
    rec = norm_text(e.get("recommendation"))
    if not rec:
        return False, "TreatmentRecommendation.recommendation missing"
    if not ok(e.get("setting")):
        e["setting"] = "General"  # sensible default
    return True, ""

def valid_figure(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("img_id")) and not ok(e.get("path")):
        return False, "Figure.img_id/path missing"
    return True, ""

def valid_flownode(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("text")):
        return False, "FlowNode.text missing"
    return True, ""

def valid_section(e: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("title")):
        return False, "Section.title missing"
    return True, ""

ENTITY_VALIDATORS = {
    "Condition": valid_condition,
    "Test": valid_test,
    "DiagnosticCriterion": valid_diagcrit,
    "GlycaemicTarget": valid_target,
    "TestRequirement": valid_requirement,
    "MonitoringProtocol": valid_monitoring,
    "TreatmentRecommendation": valid_treatment,
    "Figure": valid_figure,
    "FlowNode": valid_flownode,
    "Section": valid_section,
}

def validate_entity(e: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[bool, str]:
    if not ok(e.get("id")):
        return False, "id missing"
    etype = e.get("type")
    if not ok(etype):
        return False, "type missing"
    # Only enforce that type exists in schema if declared; otherwise allow pass-through
    schema_ents = set((schema.get("entities") or {}).keys())
    if schema_ents and etype not in schema_ents:
        # Many schemas omit helper types like FlowNode/Figure; don't drop—just warn.
        # We'll still run our relaxed validator if we have one.
        pass
    fn = ENTITY_VALIDATORS.get(etype)
    if fn:
        return fn(e)
    return True, ""  # unknown types: keep

def normalize_relation_rec(r: Dict[str, Any]) -> Dict[str, Any]:
    # standardize keys to src/dst/type
    rr = dict(r)
    if "src" not in rr and "from" in rr: rr["src"] = rr.pop("from")
    if "dst" not in rr and "to" in rr:   rr["dst"] = rr.pop("to")
    return rr

def validate_relation(r: Dict[str, Any], id_set: set, schema: Dict[str, Any]) -> Tuple[bool, str]:
    rr = normalize_relation_rec(r)
    if not ok(rr.get("type")): return False, "relation.type missing"
    if not ok(rr.get("src")):  return False, "relation.src missing"
    if not ok(rr.get("dst")):  return False, "relation.dst missing"
    if rr["src"] not in id_set: return False, "relation.src not found"
    if rr["dst"] not in id_set: return False, "relation.dst not found"
    # Allowed relation types (if present in schema)
    allowed = set((schema.get("validation") or {}).get("allowed_relationships", []))
    if allowed and rr["type"] not in allowed:
        # Keep it but flag as non-strict; some schemas lag project reality
        return True, "relation.type not in schema.allowed (kept)"
    return True, ""

# ---------- main ----------
def main():
    schema = load_json(CONFIG_DIR / "schema.json") if (CONFIG_DIR / "schema.json").exists() else {}

    entities_in, relations_in = load_inputs()

    dropped_entities: List[Tuple[str, Dict[str, Any]]] = []
    kept_entities: List[Dict[str, Any]] = []
    reason_counter_ent = defaultdict(int)

    # 1) validate entities pragmatically
    for e in entities_in:
        ok_e, reason = validate_entity(e, schema)
        if ok_e:
            kept_entities.append(e)
        else:
            dropped_entities.append((reason, e))
            reason_counter_ent[reason] += 1

    id_set = {e["id"] for e in kept_entities if "id" in e}

    dropped_relations: List[Tuple[str, Dict[str, Any]]] = []
    kept_relations: List[Dict[str, Any]] = []
    reason_counter_rel = defaultdict(int)

    # 2) validate relations with endpoint existence and allowed types (non-strict)
    for r in relations_in:
        ok_r, reason = validate_relation(r, id_set, schema)
        if ok_r:
            kept_relations.append(normalize_relation_rec(r))
            if reason:
                reason_counter_rel[reason] += 1  # informational keeps
        else:
            dropped_relations.append((reason, r))
            reason_counter_rel[reason] += 1

    # 3) write outputs
    out_ent = KG_DIR / "entities.jsonl"
    out_rel = KG_DIR / "relations.jsonl"
    write_jsonl(out_ent, kept_entities)
    write_jsonl(out_rel, kept_relations)

    # 4) report
    report = REPORTS_DIR / "07_validation_report.txt"
    with report.open("w", encoding="utf-8") as f:
        f.write(f"Input entities: {len(entities_in)}  | kept: {len(kept_entities)}  | dropped: {len(dropped_entities)}\n")
        f.write(f"Input relations: {len(relations_in)} | kept: {len(kept_relations)} | dropped: {len(dropped_relations)}\n\n")

        if reason_counter_ent:
            f.write("Top entity drop reasons:\n")
            for k, v in sorted(reason_counter_ent.items(), key=lambda x: -x[1]):
                f.write(f"  - {k}: {v}\n")
            f.write("\n")
            # examples
            if dropped_entities:
                f.write("Examples (entities):\n")
                for reason, e in dropped_entities[:20]:
                    f.write(f"- {reason}: type={e.get('type')} id={e.get('id')} {short(json.dumps(e, ensure_ascii=False))}\n")
                f.write("\n")

        if reason_counter_rel:
            f.write("Relation validation notes:\n")
            for k, v in sorted(reason_counter_rel.items(), key=lambda x: -x[1]):
                f.write(f"  - {k}: {v}\n")
            f.write("\n")
            if dropped_relations:
                f.write("Examples (relations):\n")
                for reason, r in dropped_relations[:20]:
                    f.write(f"- {reason}: {short(json.dumps(r, ensure_ascii=False))}\n")

    print(f"[ok] merged entities: {len(kept_entities)}   relations: {len(kept_relations)}")
    if dropped_entities or dropped_relations:
        print(f"[info] see report for details -> {report}")

if __name__ == "__main__":
    main()
