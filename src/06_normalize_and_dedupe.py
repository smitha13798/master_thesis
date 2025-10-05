"""
Normalize entities using ontology.yml and dedupe by (type, key fields).
Reads: outputs/kg-jsonl/entities.jsonl (+ optional more files later)
Writes: outputs/kg-jsonl/entities_normalized.jsonl
"""
from collections import defaultdict
from _helpers import CONFIG_DIR, OUTPUT_DIR, load_yaml, read_jsonl, write_jsonl, short

def lower_norm(s):
    return (s or "").strip().lower()

def build_alias_map(onto_section):
    m = {}
    for canon, info in onto_section.items():
        m[lower_norm(canon)] = canon
        for a in info.get("aliases", []):
            m[lower_norm(a)] = canon
    return m

def main():
    ontology = load_yaml(CONFIG_DIR / "ontology.yml")
    ent_in = list(read_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities.jsonl"))
    out = []
    seen = set()

    cond_map = build_alias_map(ontology.get("conditions", {}))
    inter_map = build_alias_map(ontology.get("interventions", {}))
    tests_map = build_alias_map(ontology.get("tests_and_metrics", {}))

    for e in ent_in:
        etype = e["type"]
        if etype == "Target":
            metric = e.get("metric")
            canon = tests_map.get(lower_norm(metric), metric)
            e["metric"] = canon
        elif etype == "DiagnosticCriterion":
            test = e.get("test")
            e["test"] = tests_map.get(lower_norm(test), test)
            cond = e.get("condition")
            if cond:
                e["condition"] = cond_map.get(lower_norm(cond), cond)
        elif etype == "Intervention":
            name = e.get("name")
            e["name"] = inter_map.get(lower_norm(name), name)

        # dedupe key
        key = (etype, tuple(sorted((k, str(v)) for k, v in e.items() if k not in ["source_quote","extract_method","confidence","id"])))
        if key in seen:
            continue
        seen.add(key)
        out.append(e)

    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "entities_normalized.jsonl", out)
    print(f"[ok] normalized entities: {len(out)}")

if __name__ == "__main__":
    main()
