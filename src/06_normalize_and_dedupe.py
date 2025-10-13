"""
06_normalize_and_dedupe.py (v2)
--------------------------------
Normalize + merge + dedupe the KG using ontology aliases and robust keys.

Reads:
  outputs/kg-jsonl/entities.jsonl           # canonical (rule/table)
  outputs/kg-jsonl/llm_entities.jsonl       # extra (LLM/heuristic) - optional
  outputs/kg-jsonl/relations.jsonl
  outputs/kg-jsonl/llm_relations.jsonl      # optional
  config/ontology.yml

Writes:
  outputs/kg-jsonl/entities_normalized.jsonl
  outputs/kg-jsonl/relations_normalized.jsonl
"""

from collections import defaultdict
from copy import deepcopy
import re
from typing import Dict, Any, List, Tuple, Optional

from _helpers import (
    CONFIG_DIR, OUTPUT_DIR, load_yaml, read_jsonl, write_jsonl, short
)

# -------------------- alias helpers --------------------
def lower_norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()

def build_alias_map(onto_section: Dict[str, Any]) -> Dict[str, str]:
    """
    Build lowercased alias->canonical map from ontology.yml section:
      canon:
        aliases: [..]
    """
    m = {}
    if not isinstance(onto_section, dict):
        return m
    for canon, info in onto_section.items():
      canon_l = lower_norm(canon)
      m[canon_l] = canon
      for a in (info or {}).get("aliases", []):
          m[lower_norm(a)] = canon
    return m

# -------------------- normalization dictionaries --------------------
UNICODE_CMP = {
    ">=": "≥", "=>": "≥", "≤=": "≤", "<=": "≤",
}
UNIT_NORMAL = {
    "mmol/l": "mmol/L",
    "mmol / l": "mmol/L",
    "mg/dl": "mg/dL",
    "mg / dl": "mg/dL",
    "%": "%",
}

def norm_units(u: Optional[str]) -> Optional[str]:
    if not u:
        return u
    key = lower_norm(u)
    return UNIT_NORMAL.get(key, u.replace(" ", ""))  # e.g., "mmol / L" -> "mmol/L"

def norm_cmp(op: Optional[str]) -> Optional[str]:
    if not op:
        return op
    o = op.strip()
    return UNICODE_CMP.get(o, o)

def norm_text(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()

# -------------------- per-type keys --------------------
def key_condition(e): return ("Condition", (norm_text(e.get("name")),))
def key_test(e): return ("Test", (norm_text(e.get("name")),))
def key_diagcrit(e):
    return ("DiagnosticCriterion", (
        norm_text(e.get("condition")),
        norm_text(e.get("test")),
        norm_units(e.get("units")),
        e.get("cutpoint_min"), e.get("cutpoint_max"),
        norm_cmp(e.get("comparator_min")), norm_cmp(e.get("comparator_max"))
    ))
def key_target(e):
    return ("GlycaemicTarget", (
        norm_text(e.get("metric")),
        norm_units(e.get("units")),
        e.get("lb"), e.get("ub"),
        norm_cmp(e.get("op")), e.get("value")
    ))
def key_requirement(e): return ("TestRequirement", (norm_text(e.get("name")), norm_text(e.get("value"))))
def key_monitoring(e): return ("MonitoringProtocol", (norm_text(e.get("parameter")), norm_text(e.get("value_text")), norm_units(e.get("units"))))
def key_treatment(e): return ("TreatmentRecommendation", (norm_text(e.get("setting")), norm_text(e.get("recommendation"))))
def key_figure(e): return ("Figure", (norm_text(e.get("img_id")),))
def key_flownode(e): return ("FlowNode", (norm_text(e.get("figure_id")), norm_text(e.get("text"))))
def key_section(e): return ("Section", (norm_text(e.get("title")),))

KEY_FUNCS = {
    "Condition": key_condition,
    "Test": key_test,
    "DiagnosticCriterion": key_diagcrit,
    "GlycaemicTarget": key_target,
    "TestRequirement": key_requirement,
    "MonitoringProtocol": key_monitoring,
    "TreatmentRecommendation": key_treatment,
    "Figure": key_figure,
    "FlowNode": key_flownode,
    "Section": key_section,
}

# -------------------- core normalization --------------------
def apply_alias(name: Optional[str], amap: Dict[str, str]) -> Optional[str]:
    if not name:
        return name
    return amap.get(lower_norm(name), name)

def norm_entity(e: Dict[str, Any], cond_map, test_map) -> Dict[str, Any]:
    et = e.get("type")
    ee = dict(e)

    # Normalize generic textual fields
    for fld in ("name","title","text","parameter","recommendation","setting","metric"):
        if fld in ee:
            ee[fld] = norm_text(ee[fld])

    # Units/comparators
    if "units" in ee: ee["units"] = norm_units(ee.get("units"))
    if "op" in ee:    ee["op"]    = norm_cmp(ee.get("op"))
    if "comparator_min" in ee: ee["comparator_min"] = norm_cmp(ee.get("comparator_min"))
    if "comparator_max" in ee: ee["comparator_max"] = norm_cmp(ee.get("comparator_max"))

    # Apply alias maps to targeted fields
    if et == "Condition":
        ee["name"] = apply_alias(ee.get("name"), cond_map)
    elif et == "Test":
        ee["name"] = apply_alias(ee.get("name"), test_map)
    elif et == "DiagnosticCriterion":
        ee["condition"] = apply_alias(ee.get("condition"), cond_map)
        ee["test"] = apply_alias(ee.get("test"), test_map)
        ee["units"] = norm_units(ee.get("units"))
    elif et == "GlycaemicTarget":
        ee["metric"] = apply_alias(ee.get("metric"), test_map)  # metric aligns with test names (HbA1c, FPG, etc.)
        ee["units"] = norm_units(ee.get("units"))
        # drop targets that have neither range nor comparator/value (noise)
        if not any([ee.get("lb"), ee.get("ub"), ee.get("op"), ee.get("value")]):
            ee["_drop"] = True
    elif et == "TestRequirement":
        pass
    elif et == "MonitoringProtocol":
        ee["units"] = norm_units(ee.get("units"))
    elif et == "TreatmentRecommendation":
        # light normalization for trailing periods etc.
        rec = ee.get("recommendation")
        if rec:
            ee["recommendation"] = rec.rstrip(" .;")
    # Figures, FlowNodes, Sections need minimal changes
    return ee

def merge_provenance(dst: Dict[str, Any], src: Dict[str, Any]):
    """Merge provenance-ish fields from src into dst without bloating."""
    # Keep first page_id/table_id but collect pages list
    pages = set()
    for k in ("page_id", "source_page"):
        if dst.get(k) is not None: pages.add(dst.get(k))
        if src.get(k) is not None: pages.add(src.get(k))
    if pages:
        # prefer smallest page as canonical page_id
        dst["page_id"] = min(p for p in pages if isinstance(p, int))
    if src.get("table_id") and not dst.get("table_id"):
        dst["table_id"] = src.get("table_id")
    # short quotes (keep first non-empty)
    if not dst.get("source_quote") and src.get("source_quote"):
        dst["source_quote"] = short(src.get("source_quote"))
    # confidence: max
    if "confidence" in src:
        dst["confidence"] = max(dst.get("confidence", 0.0), float(src["confidence"]))

# -------------------- main --------------------
def main():
    ontology = load_yaml(CONFIG_DIR / "ontology.yml")

    cond_map = build_alias_map(ontology.get("conditions", {}))
    test_map = build_alias_map(ontology.get("tests_and_metrics", {}))
    # interventions not used as separate entity class in current KG; TreatmentRecommendation stays textual.

    # 1) Load entities (canonical + llm if present)
    ent_path = OUTPUT_DIR / "kg-jsonl" / "entities.jsonl"
    ent_llm_path = OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl"
    ent_in = list(read_jsonl(ent_path)) if ent_path.exists() else []
    ent_in += list(read_jsonl(ent_llm_path)) if ent_llm_path.exists() else []

    # 2) Normalize & dedupe with robust keys
    kept_by_key: Dict[Tuple[str, Tuple], Dict[str, Any]] = {}
    id_map: Dict[str, str] = {}  # old_id -> kept_id

    for e in ent_in:
        et = e.get("type")
        if et not in KEY_FUNCS:
            # keep unknown types but with generic key that dedupes exact clones
            et = e["type"] = str(et or "Entity")
        ee = norm_entity(e, cond_map, test_map)
        if ee.get("_drop"):
            continue

        # Build type-specific key
        key_fn = KEY_FUNCS.get(et)
        key = key_fn(ee) if key_fn else (et, tuple(sorted((k, str(v)) for k, v in ee.items() if k not in ("id","source_quote","extract_method","confidence"))))

        if key in kept_by_key:
            # merge into existing
            kept = kept_by_key[key]
            merge_provenance(kept, ee)
            id_map[e.get("id")] = kept.get("id", e.get("id"))
        else:
            kept = deepcopy(ee)
            kept_by_key[key] = kept
            id_map[e.get("id")] = kept.get("id", e.get("id"))

    entities_out = list(kept_by_key.values())

    # 3) Ensure core singleton nodes exist (resolve placeholders)
    # Map well-known placeholders to actual entities by alias
    # Find Diabetes and common Tests
    name2id = defaultdict(lambda: None)
    for n in entities_out:
      if n.get("type") == "Condition":
          name2id[lower_norm(n.get("name"))] = n.get("id")
      if n.get("type") == "Test":
          name2id[lower_norm(n.get("name"))] = n.get("id")

    placeholder_map = {}
    # cond_diabetes
    did = name2id.get(lower_norm(cond_map.get("diabetes","Diabetes")))
    if did: placeholder_map["cond_diabetes"] = did
    # tests
    for tname in ["HbA1c","FPG","Post-prandial Glucose","CGM","2h OGTT","Glucose"]:
        tid = name2id.get(lower_norm(apply_alias(tname, test_map) or tname))
        if tid:
            placeholder_map[f"test_{tname}"] = tid

    # 4) Load relations (canonical + llm) and rewire to kept IDs
    rel_path = OUTPUT_DIR / "kg-jsonl" / "relations.jsonl"
    rel_llm_path = OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl"
    rel_in = list(read_jsonl(rel_path)) if rel_path.exists() else []
    rel_in += list(read_jsonl(rel_llm_path)) if rel_llm_path.exists() else []

    # Rewire src/dst -> kept IDs (via id_map + placeholder_map)
    def remap_id(x: Optional[str]) -> Optional[str]:
        if not x:
            return x
        if x in placeholder_map:
            return placeholder_map[x]
        return id_map.get(x, x)

    rel_seen = set()
    relations_out: List[Dict[str, Any]] = []
    for r in rel_in:
        src = remap_id(r.get("src") or r.get("from"))
        dst = remap_id(r.get("dst") or r.get("to"))
        typ = r.get("type")
        if not src or not dst or not typ:
            continue
        # dedupe key without volatile fields
        props = {k: v for k, v in r.items() if k not in ("src","dst","from","to","type")}
        key = (src, typ, dst, tuple(sorted(props.items())))
        if key in rel_seen:
            continue
        rel_seen.add(key)
        rr = {"src": src, "type": typ, "dst": dst}
        rr.update(props)
        relations_out.append(rr)

    # 5) Drop relations pointing to non-existent nodes (after rewiring)
    valid_ids = {e.get("id") for e in entities_out if e.get("id")}
    relations_out = [r for r in relations_out if r["src"] in valid_ids and r["dst"] in valid_ids]

    # 6) Write
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities_normalized.jsonl", entities_out)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "relations_normalized.jsonl", relations_out)

    print(f"[ok] normalized entities: {len(entities_out)}")
    print(f"[ok] normalized relations: {len(relations_out)}")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "entities_normalized.jsonl")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "relations_normalized.jsonl")

if __name__ == "__main__":
    main()
