"""
Rule-based extraction for Targets and DiagnosticCriterion.
Reads: data/interim/chunks.jsonl
Writes: outputs/kg-jsonl/entities.jsonl and relations.jsonl (appends/overwrites)
"""
from pathlib import Path
import re, json
from _helpers import (
    ensure_dirs,
    CONFIG_DIR,
    INTERIM_DIR,
    OUTPUT_DIR,
    load_yaml,
    read_jsonl,
    write_jsonl,
    short,
)

def main():
    ensure_dirs()
    patterns = load_yaml(CONFIG_DIR / "patterns.yml")
    numbers = patterns["numbers_units"]
    targets_pat = patterns["targets"]
    diag_kw = patterns["diagnosis_keywords"]

    chunks = list(read_jsonl(INTERIM_DIR / "chunks.jsonl"))
    entities = []
    relations = []

    # Compile regexes
    re_range_mmol = re.compile(numbers["range_mmol"])
    re_cmp_mmol = re.compile(numbers["cmp_value_mmol"])
    re_cmp_percent = re.compile(numbers["cmp_value_percent"])
    re_hba1c = re.compile(targets_pat["hba1c_line"], re.I)
    re_pp = re.compile(targets_pat["smbg_postprandial"], re.I)
    re_fast = re.compile(targets_pat["smbg_fasting"], re.I)
    re_tir = re.compile(targets_pat["tir_cgm"], re.I)

    # Simple IDs
    tid = 0
    did = 0

    for ch in chunks:
        text = ch["text"]
        page = ch["source"]["page"]

        # HbA1c comparator rule
        if re_hba1c.search(text):
            for m in re_cmp_percent.finditer(text):
                comp, val = m.group(1), float(m.group(2))
                tid += 1
                t_id = f"t_hba1c_{tid:03d}"
                entities.append({
                    "type": "Target",
                    "id": t_id,
                    "metric": "HbA1c",
                    "comparator": comp,
                    "value": val,
                    "units": "%",
                    "source_page": page,
                    "source_quote": short(text),
                    "confidence": 0.8,
                    "extract_method": "rule"
                })

        # SMBG ranges (fasting/post-prandial)
        for m in re_range_mmol.finditer(text):
            lo, hi = float(m.group(1)), float(m.group(2))
            metric = None
            if re_pp.search(text):
                metric = "SMBG Postprandial"
            elif re_fast.search(text):
                metric = "SMBG Fasting"
            if metric:
                tid += 1
                t_id = f"t_smbg_{tid:03d}"
                entities.append({
                    "type": "Target",
                    "id": t_id,
                    "metric": metric,
                    "range": f"{lo}–{hi}",
                    "units": "mmol/L",
                    "source_page": page,
                    "source_quote": short(text),
                    "confidence": 0.75,
                    "extract_method": "rule"
                })

        # TIR CGM mentions (no numeric rule here, just a Target stub)
        if re_tir.search(text):
            tid += 1
            entities.append({
                "type": "Target",
                "id": f"t_tir_{tid:03d}",
                "metric": "CGM Time-in-Range",
                "units": "%",
                "source_page": page,
                "source_quote": short(text),
                "confidence": 0.6,
                "extract_method": "rule"
            })

        # DiagnosticCriterion heuristic from keywords + numbers
        # Don't OR-join patterns that include (?i) with "|"; test each separately.
        cond_hit = any(re.search(p, text) for p in diag_kw["conditions"])
        test_hit = any(re.search(p, text) for p in diag_kw["tests"])

        if cond_hit and test_hit:
            # try to capture a range or comparator in mmol or mg/dL
            m1 = re_range_mmol.search(text)
            m2 = re_cmp_mmol.search(text)
            if m1 or m2:
                did += 1
                e = {
                    "type": "DiagnosticCriterion",
                    "id": f"diag_{did:03d}",
                    "authority": "IDF",
                    "status": "established",
                    "condition": "Diabetes",  # heuristic
                    "test": "FPG/OGTT/HbA1c",
                    "units": "mmol/L",
                    "source_page": page,
                    "source_quote": short(text),
                    "confidence": 0.55,
                    "extract_method": "rule"
                }
                if m1:
                    e["cutpoint_min"] = float(m1.group(1))
                    e["cutpoint_max"] = float(m1.group(2))
                if m2:
                    e["cutpoint_min"] = float(m2.group(2))
                    e["comparator_min"] = m2.group(1)
                entities.append(e)

    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities.jsonl", entities)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "relations.jsonl", relations)
    print(f"[ok] rule-extracted entities: {len(entities)}, relations: {len(relations)}")
    print("  ->", OUTPUT_DIR / "kg-jsonl" / "entities.jsonl")

if __name__ == "__main__":
    main()
