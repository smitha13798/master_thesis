"""
04_rule_extract_targets_diagnostics.py  (v2.2 verbose)
------------------------------------------------------
Fuses:
- chunks/sections (text rules)
- structured tables: diagnostic_criteria / test_requirements / glycaemic_targets /
                     monitoring_protocols / treatment_recommendations
- figures + (optional) flow nodes/edges

Adds:
- Verbose logging of inputs and outputs
- Defensive creation of output directories
- PCRE (?<name>) -> Python (?P<name>) regex conversion + safe compile
"""

from pathlib import Path
import re
import sys
import argparse
from typing import Dict, Any, List, Tuple, Optional

from _helpers import (
    ensure_dirs, CONFIG_DIR, INTERIM_DIR, OUTPUT_DIR,
    load_yaml, read_jsonl, write_jsonl, short, stable_id
)

# --------------------------- cli ---------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true", help="print detailed progress")
    return ap.parse_args()

# --------------------------- utilities ---------------------------
def norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()) if s is not None else ""

def add_entity(store: Dict[Tuple[str, Tuple], Dict[str, Any]],
               etype: str, key: Tuple, props: Dict[str, Any]) -> Dict[str, Any]:
    k = (etype, key)
    if k in store:
        ent = store[k]
        for kk, vv in props.items():
            if vv is not None and ent.get(kk) in (None, "", []):
                ent[kk] = vv
        return ent
    eid = stable_id(etype, *[str(x) for x in key], prefix=f"{etype[:3].lower()}_")
    ent = {"type": etype, "id": eid}
    ent.update(props)
    store[k] = ent
    return ent

def add_relation(relset: set, out: List[Dict[str, Any]], src_id: str, rtype: str, dst_id: str, **props):
    key = (src_id, rtype, dst_id, tuple(sorted(props.items())))
    if key in relset:
        return
    relset.add(key)
    row = {"src": src_id, "type": rtype, "dst": dst_id}
    if props:
        row.update(props)
    out.append(row)

# ----------- pattern helpers: PCRE -> Python & safe compile -----------
_PCRE_NAMED_GROUP = re.compile(r"\(\?\<([A-Za-z_]\w*)\>")
def pcre_to_python_regex(pat: str) -> str:
    if not isinstance(pat, str):
        return pat
    return _PCRE_NAMED_GROUP.sub(r"(?P<\1>", pat)

def safe_re(pattern: Optional[str], default: str, flags=0):
    primary = pcre_to_python_regex(pattern or default)
    try:
        return re.compile(primary, flags)
    except re.error:
        fallback = pcre_to_python_regex(default)
        return re.compile(fallback, flags)

# ------------------------ normalizers ----------------------------
TEST_ALIASES = {
    "fpg": "FPG",
    "fasting plasma glucose": "FPG",
    "fasting glucose": "FPG",
    "ogtt": "2h OGTT",
    "2 h ogtt": "2h OGTT",
    "2h ogtt": "2h OGTT",
    "hba1c": "HbA1c",
    "cgm": "CGM",
    "post-prandial": "Post-prandial Glucose",
    "postprandial": "Post-prandial Glucose",
}
def norm_test(name: str) -> str:
    n = norm(name).lower()
    return TEST_ALIASES.get(n, name.strip())

# --------------------------- main -------------------------------
def main():
    args = parse_args()
    ensure_dirs()
    # Ensure output dirs
    (OUTPUT_DIR / "kg-jsonl").mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print(f"[cfg] CONFIG_DIR = {CONFIG_DIR.resolve()}")
        print(f"[in ] INTERIM_DIR = {INTERIM_DIR.resolve()}")
        print(f"[out] OUTPUT_DIR = {OUTPUT_DIR.resolve()}")

    # Load patterns (optional)
    pat_path = CONFIG_DIR / "patterns.yml"
    patterns = load_yaml(pat_path) if pat_path.exists() else {}
    numbers = patterns.get("numbers_units", {}) if isinstance(patterns, dict) else {}

    # --- Inputs (print counts) ---
    def j(path: Path, label: str) -> List[Dict[str, Any]]:
        if not path.exists():
            if args.verbose:
                print(f"[miss] {label}: {path}")
            return []
        rows = list(read_jsonl(path))
        print(f"[load] {label}: {len(rows)}  ({path})")
        return rows

    sections = j(INTERIM_DIR / "sections.jsonl", "sections")
    chunks = j(INTERIM_DIR / "chunks.jsonl", "chunks")

    diag_tbl = j(INTERIM_DIR / "diagnostic_criteria.jsonl", "diagnostic_criteria")
    test_reqs = j(INTERIM_DIR / "test_requirements.jsonl", "test_requirements")
    gly_targets = j(INTERIM_DIR / "glycaemic_targets.jsonl", "glycaemic_targets")
    monitors = j(INTERIM_DIR / "monitoring_protocols.jsonl", "monitoring_protocols")
    treatments = j(INTERIM_DIR / "treatment_recommendations.jsonl", "treatment_recommendations")

    figures = j(INTERIM_DIR / "figures.jsonl", "figures")
    flow_nodes = j(INTERIM_DIR / "flow_nodes.jsonl", "flow_nodes")
    flow_edges = j(INTERIM_DIR / "flow_edges.jsonl", "flow_edges")

    # --- Stores
    entities_by_key: Dict[Tuple[str, Tuple], Dict[str, Any]] = {}
    relations: List[Dict[str, Any]] = []
    rel_dedupe: set = set()

    # Seed conditions
    cond_diabetes = add_entity(entities_by_key, "Condition", ("Diabetes",), {"name": "Diabetes"})
    add_entity(entities_by_key, "Condition", ("Intermediate hyperglycaemia",), {"name": "Intermediate hyperglycaemia"})

    # 1) DIAGNOSTIC criteria
    for row in diag_tbl:
        condition = row.get("name") or "Diabetes"
        test = norm_test(row.get("test_ref", ""))
        units = row.get("units")

        cond = add_entity(entities_by_key, "Condition", (condition,), {"name": condition})
        test_ent = add_entity(entities_by_key, "Test", (test,), {"name": test})

        crit_props = {
            "authority": row.get("authority") or "IDF/WHO/ADA",
            "status": row.get("status") or "established",
            "units": units,
            "cutpoint_min": row.get("cutpoint_min"),
            "cutpoint_max": row.get("cutpoint_max"),
            "comparator_min": row.get("comparator_min"),
            "comparator_max": row.get("comparator_max"),
            "page_id": row.get("page_id"),
            "table_id": row.get("table_id"),
        }
        crit = add_entity(
            entities_by_key, "DiagnosticCriterion",
            (condition, test, units, crit_props["cutpoint_min"], crit_props["cutpoint_max"], crit_props["comparator_min"], crit_props["comparator_max"]),
            {"condition": condition, "test": test, **crit_props}
        )
        add_relation(rel_dedupe, relations, cond["id"], "DEFINED_BY", crit["id"])
        add_relation(rel_dedupe, relations, crit["id"], "MEASURED_BY", test_ent["id"])

    # 2) TEST REQUIREMENTS
    for row in test_reqs:
        test = norm_test(row.get("test_name", ""))
        if not test:
            continue
        req_label = norm(row.get("requirement", "Requirement"))
        value = norm(row.get("value", ""))
        test_ent = add_entity(entities_by_key, "Test", (test,), {"name": test})
        req_ent = add_entity(entities_by_key, "TestRequirement", (req_label, value), {"name": req_label, "value": value})
        add_relation(rel_dedupe, relations, test_ent["id"], "REQUIRES", req_ent["id"], page_id=row.get("page_id"), table_id=row.get("table_id"))

    # 3) GLYCAEMIC TARGETS
    for row in gly_targets:
        metric = norm(row.get("metric", ""))
        if not metric:
            continue
        units = row.get("units")
        lb, ub, op, val = row.get("lb"), row.get("ub"), row.get("op"), row.get("value")
        tgt_key = (metric, units, lb, ub, op, val)
        tgt = add_entity(entities_by_key, "GlycaemicTarget", tgt_key, {
            "metric": metric, "units": units, "lb": lb, "ub": ub, "op": op, "value": val,
            "page_id": row.get("page_id"), "table_id": row.get("table_id")
        })
        if "pre-prandial" in metric.lower() or "fasting" in metric.lower():
            test = "FPG"
        elif "post-prandial" in metric.lower():
            test = "Post-prandial Glucose"
        else:
            test = "Glucose"
        test_ent = add_entity(entities_by_key, "Test", (test,), {"name": test})
        add_relation(rel_dedupe, relations, tgt["id"], "APPLIES_TO_TEST", test_ent["id"])
        add_relation(rel_dedupe, relations, cond_diabetes["id"], "HAS_TARGET", tgt["id"])

    # 4) MONITORING PROTOCOLS
    for row in monitors:
        param = norm(row.get("parameter", ""))
        if not param:
            continue
        mp = add_entity(entities_by_key, "MonitoringProtocol", (param, row.get("value_text")), {
            "parameter": param, "value_text": row.get("value_text"), "units": row.get("units"),
            "page_id": row.get("page_id"), "table_id": row.get("table_id")
        })
        if "cgm" in param.lower() or "time in range" in param.lower():
            test_ent = add_entity(entities_by_key, "Test", ("CGM",), {"name": "CGM"})
            add_relation(rel_dedupe, relations, test_ent["id"], "HAS_PROTOCOL", mp["id"])
        else:
            add_relation(rel_dedupe, relations, cond_diabetes["id"], "HAS_PROTOCOL", mp["id"])

    # 5) TREATMENT RECOMMENDATIONS
    for row in treatments:
        setting = norm(row.get("setting", "")) or "General"
        rec = norm(row.get("recommendation", ""))
        if not rec:
            continue
        tr = add_entity(entities_by_key, "TreatmentRecommendation", (setting, rec), {
            "setting": setting, "recommendation": rec,
            "page_id": row.get("page_id"), "table_id": row.get("table_id")
        })
        add_relation(rel_dedupe, relations, cond_diabetes["id"], "RECOMMENDS", tr["id"])

    # 6) FIGURES & flows
    page_to_section_title: Dict[int, str] = {}
    for s in sections:
        if not s.get("page_start"):
            continue
        for p in range(s["page_start"], (s.get("page_end") or s["page_start"]) + 1):
            page_to_section_title[p] = s.get("title")

    figures = figures  # already loaded
    for f in figures:
        fig = add_entity(entities_by_key, "Figure", (f.get("img_id"),), {
            "img_id": f.get("img_id"), "path": f.get("path"), "page_id": f.get("page_id"),
            "caption_number": f.get("caption_number"), "caption_text": f.get("caption_text"),
            "figure_type": f.get("figure_type"), "aspect_ratio": f.get("aspect_ratio"),
            "edge_density": f.get("edge_density")
        })
        sec_title = page_to_section_title.get(f.get("page_id"))
        if sec_title:
            sec = add_entity(entities_by_key, "Section", (sec_title,), {"title": sec_title})
            add_relation(rel_dedupe, relations, sec["id"], "HAS_FIGURE", fig["id"])

    for n in flow_nodes:
        fig_id = n.get("img_id")
        node = add_entity(entities_by_key, "FlowNode", (fig_id, norm(n.get("text",""))), {
            "figure_id": fig_id, "text": norm(n.get("text",""))
        })
        if fig_id:
            fig_ent = add_entity(entities_by_key, "Figure", (fig_id,), {"img_id": fig_id})
            add_relation(rel_dedupe, relations, node["id"], "IN_FIGURE", fig_ent["id"])

    for e in flow_edges:
        src_txt = norm(e.get("from_text", ""))
        dst_txt = norm(e.get("to_text", ""))
        fig_id = e.get("img_id")
        if not src_txt or not dst_txt:
            continue
        src = add_entity(entities_by_key, "FlowNode", (fig_id, src_txt), {"figure_id": fig_id, "text": src_txt})
        dst = add_entity(entities_by_key, "FlowNode", (fig_id, dst_txt), {"figure_id": fig_id, "text": dst_txt})
        add_relation(rel_dedupe, relations, src["id"], "FLOWS_TO", dst["id"])

    # 7) Rule-based augmentation from CHUNKS (safe patterns)
    re_range_mmol = safe_re(
        numbers.get("range_mmol"),
        r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*mmol\/?L",
        re.I
    )
    re_cmp_percent = safe_re(
        numbers.get("cmp_value_percent"),
        r"(≥|<=|≤|>|<)\s*(\d+(?:\.\d+)?)\s*%",
        re.I
    )
    re_hba1c_line = safe_re(r"HbA1c", r"HbA1c", re.I)
    re_pp = safe_re(r"post[- ]?prandial", r"post[- ]?prandial", re.I)
    re_fast = safe_re(r"fasting", r"fasting", re.I)
    re_tir = safe_re(r"time[- ]in[- ]range|tir", r"time[- ]in[- ]range|tir", re.I)

    for ch in chunks:
        text = ch.get("text", "")
        page = ch.get("page_id") or ch.get("page") or ch.get("source", {}).get("page")

        if re_hba1c_line.search(text):
            for m in re_cmp_percent.finditer(text):
                comp, val = m.group(1), float(m.group(2))
                tgt = add_entity(entities_by_key, "GlycaemicTarget",
                                 ("HbA1c", "%", None, None, comp, val),
                                 {"metric": "HbA1c", "units": "%", "op": comp, "value": val,
                                  "page_id": page, "source_quote": short(text), "confidence": 0.6, "extract_method": "rule"})
                add_relation(rel_dedupe, relations, cond_diabetes["id"], "HAS_TARGET", tgt["id"])

        for m in re_range_mmol.finditer(text):
            lo, hi = float(m.group(1)), float(m.group(2))
            metric = "SMBG Fasting" if re_fast.search(text) else ("SMBG Post-prandial" if re_pp.search(text) else None)
            if not metric:
                continue
            tgt = add_entity(entities_by_key, "GlycaemicTarget",
                             (metric, "mmol/L", lo, hi, None, None),
                             {"metric": metric, "units": "mmol/L", "lb": lo, "ub": hi,
                              "page_id": page, "source_quote": short(text), "confidence": 0.55, "extract_method": "rule"})
            add_relation(rel_dedupe, relations, cond_diabetes["id"], "HAS_TARGET", tgt["id"])

        if re_tir.search(text):
            mp = add_entity(entities_by_key, "MonitoringProtocol", ("CGM Time-in-Range mention", short(text)),
                            {"parameter": "CGM Time-in-Range (mention)", "value_text": None,
                             "page_id": page, "source_quote": short(text), "confidence": 0.5, "extract_method": "rule"})
            test_ent = add_entity(entities_by_key, "Test", ("CGM",), {"name": "CGM"})
            add_relation(rel_dedupe, relations, test_ent["id"], "HAS_PROTOCOL", mp["id"])

    # ------------------------- write outputs -------------------------
    entities = list(entities_by_key.values())
    ent_path = (OUTPUT_DIR / "kg-jsonl" / "entities.jsonl").resolve()
    rel_path = (OUTPUT_DIR / "kg-jsonl" / "relations.jsonl").resolve()
    write_jsonl(ent_path, entities)
    write_jsonl(rel_path, relations)

    print(f"[ok] rule+structured entities: {len(entities)} | relations: {len(relations)}")
    print(f"[wrote] {ent_path}")
    print(f"[wrote] {rel_path}")

if __name__ == "__main__":
    main()
