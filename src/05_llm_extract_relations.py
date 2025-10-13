"""
05_llm_extract_relations.py (v2.2)
- LLM or heuristic extraction of extra entities/relations from prose chunks
- Resolves onto canonical graph entities to avoid dupes
- Robust Ollama client + safe page handling (no KeyErrors)

Run examples:
  # Heuristic only (no model calls)
  python src/05_llm_extract_relations.py --provider none

  # Ollama (local)
  python src/05_llm_extract_relations.py --provider ollama --model llama3

  # Override Ollama URL
  python src/05_llm_extract_relations.py --provider ollama --model qwen2.5:3b-instruct --ollama-url http://127.0.0.1:11434
"""
import os, sys, json, argparse, re
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

from _helpers import (
    CONFIG_DIR, INTERIM_DIR, OUTPUT_DIR, ensure_dirs,
    load_json, read_jsonl, write_jsonl, short
)

# -------------------- Small utils --------------------
def norm(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def page_of(ch: Dict[str, Any]) -> int:
    """Robustly fetch a page number from various layouts."""
    if isinstance(ch.get("source"), dict) and isinstance(ch["source"].get("page"), int):
        return ch["source"]["page"]
    if isinstance(ch.get("page_id"), int):
        return ch["page_id"]
    if isinstance(ch.get("page"), int):
        return ch["page"]
    return -1

def text_of(ch: Dict[str, Any]) -> str:
    return ch.get("text") or ch.get("content") or ch.get("raw") or ""

# ---------------- Prompt scaffolding ----------------
def build_schema_brief(schema: Dict[str, Any]) -> str:
    ents = ", ".join(sorted(schema["entities"].keys()))
    rels = ", ".join(sorted(schema["validation"]["allowed_relationships"]))
    return f"Entities: {ents}\nRelations: {rels}"

SYS_PROMPT = """You are an expert information extractor.
Extract a knowledge graph from the TEXT according to the SCHEMA and KNOWN FACTS (which are authoritative).
Return STRICT JSON with keys: entities (list), relations (list), source (page,start_char,end_char), confidence (0..1).
Rules:
- Prefer KNOWN FACTS: if the text implies something already listed, reference the same values/names.
- Entities MUST include 'id' (unique within this chunk) and a schema 'type'.
- Only these entity types are allowed: {entity_types}
- Relations MUST include 'type' (from schema) and 'from'/'to' referencing entity IDs (from your 'entities' array).
- Use consistent fields for clinical data (metric, units, lb/ub or comparator/value, etc.).
- Include short 'source_quote' (<= 160 chars). NO markdown fences, NO extra commentary.
"""

USER_TEMPLATE = """SCHEMA
{schema_brief}

KNOWN FACTS ON THIS PAGE
{facts}

TEXT (page={page})
{chunk}

Return ONLY JSON.
"""

def clean_json_maybe(s: str) -> Dict[str, Any]:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
    m1 = s.find("{"); m2 = s.rfind("}")
    s2 = s[m1:m2+1] if (m1 != -1 and m2 != -1) else s
    try:
        return json.loads(s2)
    except Exception:
        return {}

# ---------------- LLM backends ----------------
def call_openai(model: str, system: str, user: str, temperature: float = 0.0) -> str:
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""

def call_ollama(model: str, system: str, user: str, temperature: float = 0.0, base_url: Optional[str] = None) -> str:
    """
    Robust Ollama caller:
    - Normalizes base URL (strip any '/api/*')
    - Try /api/chat first
    - If 404, fallback to /api/generate
    """
    import requests, re as _re

    base_env = (base_url or os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
    base = _re.sub(r"/api(?:/.*)?$", "", base_env, flags=_re.I)
    chat_url = base + "/api/chat"
    gen_url  = base + "/api/generate"

    chat_payload = {
        "model": model or "llama3",
        "messages": [{"role":"system","content":system},{"role":"user","content":user}],
        "options": {"temperature": temperature, "num_predict": 768},
        "keep_alive": "10m",
        "stream": False
    }
    try:
        r = requests.post(chat_url, json=chat_payload, timeout=240)
        if r.status_code == 404:
            raise requests.HTTPError("404 on /api/chat, trying /api/generate", response=r)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict):
            msg = (data.get("message") or {}).get("content")
            if msg:
                return msg
            if data.get("choices"):
                return (data["choices"][0].get("message") or {}).get("content","")
            if "message" in data and isinstance(data["message"], dict):
                return data["message"].get("content","")
            return json.dumps(data)
        return str(data)
    except requests.HTTPError as e:
        if getattr(e, "response", None) is not None and e.response.status_code == 404:
            prompt = f"System:\n{system}\n\nUser:\n{user}"
            gen_payload = {
                "model": model or "llama3",
                "prompt": prompt,
                "options": {"temperature": temperature, "num_predict": 768},
                "keep_alive": "10m",
                "stream": False
            }
            rr = requests.post(gen_url, json=gen_payload, timeout=240)
            rr.raise_for_status()
            g = rr.json()
            if isinstance(g, dict) and "response" in g:
                return g["response"]
            return json.dumps(g)
        raise
    except requests.RequestException as e:
        raise RuntimeError(f"Ollama connection error: {e}") from e

# ---------------- Canonical entity resolution ----------------
TEST_ALIASES = {
    "fpg": "FPG",
    "fasting plasma glucose": "FPG",
    "fasting glucose": "FPG",
    "ogtt": "2h OGTT",
    "2 h ogtt": "2h OGTT",
    "2h ogtt": "2h OGTT",
    "hba1c": "HbA1c",
    "post-prandial": "Post-prandial Glucose",
    "postprandial": "Post-prandial Glucose",
    "cgm": "CGM",
}
def norm_test(name: str) -> str:
    key = norm(name).lower()
    return TEST_ALIASES.get(key, name.strip())

def load_canonical_entities(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    idx = {"by_id": {}, "by_type": defaultdict(list)}
    if not path or not os.path.exists(path):
        return idx
    for row in read_jsonl(path):
        idx["by_id"][row["id"]] = row
        idx["by_type"][row.get("type","")].append(row)
    return idx

def key_diagcrit(e):
    return (e.get("condition"), e.get("test"), e.get("units"),
            e.get("cutpoint_min"), e.get("cutpoint_max"),
            e.get("comparator_min"), e.get("comparator_max"))

def key_target(e):
    return (e.get("metric"), e.get("units"), e.get("lb"), e.get("ub"),
            e.get("op"), e.get("value"))

def key_req(e):
    return (e.get("name"), e.get("value"))

def key_mp(e):
    return (e.get("parameter"), e.get("value_text"), e.get("units"))

def key_tr(e):
    return (e.get("setting"), e.get("recommendation"))

def build_secondary_indices(idx):
    sec = {}
    sec["Condition"] = {norm(e.get("name","")).lower(): e["id"] for e in idx["by_type"].get("Condition", [])}
    sec["Test"] = {norm_test(e.get("name","")): e["id"] for e in idx["by_type"].get("Test", [])}
    sec["DiagnosticCriterion"] = {key_diagcrit(e): e["id"] for e in idx["by_type"].get("DiagnosticCriterion", [])}
    sec["GlycaemicTarget"] = {key_target(e): e["id"] for e in idx["by_type"].get("GlycaemicTarget", [])}
    sec["TestRequirement"] = {key_req(e): e["id"] for e in idx["by_type"].get("TestRequirement", [])}
    sec["MonitoringProtocol"] = {key_mp(e): e["id"] for e in idx["by_type"].get("MonitoringProtocol", [])}
    sec["TreatmentRecommendation"] = {key_tr(e): e["id"] for e in idx["by_type"].get("TreatmentRecommendation", [])}
    sec["Figure"] = {e.get("img_id"): e["id"] for e in idx["by_type"].get("Figure", []) if e.get("img_id")}
    sec["Section"] = {norm(e.get("title","")).lower(): e["id"] for e in idx["by_type"].get("Section", [])}
    return sec

def resolve_llm_entity_to_canonical(e: Dict[str, Any], sec_idx: Dict[str, Dict]) -> Optional[str]:
    t = e.get("type")
    if not t:
        return None
    if t == "Condition":
        return sec_idx["Condition"].get(norm(e.get("name","")).lower())
    if t == "Test":
        return sec_idx["Test"].get(norm_test(e.get("name","")))
    if t == "DiagnosticCriterion":
        return sec_idx["DiagnosticCriterion"].get(key_diagcrit(e))
    if t == "GlycaemicTarget":
        return sec_idx["GlycaemicTarget"].get(key_target(e))
    if t == "TestRequirement":
        return sec_idx["TestRequirement"].get(key_req(e))
    if t == "MonitoringProtocol":
        return sec_idx["MonitoringProtocol"].get(key_mp(e))
    if t == "TreatmentRecommendation":
        return sec_idx["TreatmentRecommendation"].get(key_tr(e))
    if t == "Figure":
        return sec_idx["Figure"].get(e.get("img_id"))
    if t == "Section":
        return sec_idx["Section"].get(norm(e.get("title","")).lower())
    return None

# ---------------- Page facts (prompt conditioning) ----------------
def bucket_by_page(rows: List[Dict[str, Any]], key="page_id") -> Dict[int, List[Dict[str, Any]]]:
    out = defaultdict(list)
    for r in rows:
        p = r.get(key)
        if isinstance(p, int):
            out[p].append(r)
    return out

def load_interim_facts() -> Dict[str, Dict[int, List[Dict[str, Any]]]]:
    interim = {}
    interim["diagnostic_criteria"] = bucket_by_page(list(read_jsonl(INTERIM_DIR / "diagnostic_criteria.jsonl"))) if (INTERIM_DIR / "diagnostic_criteria.jsonl").exists() else {}
    interim["test_requirements"]   = bucket_by_page(list(read_jsonl(INTERIM_DIR / "test_requirements.jsonl")))   if (INTERIM_DIR / "test_requirements.jsonl").exists() else {}
    interim["glycaemic_targets"]   = bucket_by_page(list(read_jsonl(INTERIM_DIR / "glycaemic_targets.jsonl")))   if (INTERIM_DIR / "glycaemic_targets.jsonl").exists() else {}
    interim["monitoring_protocols"]= bucket_by_page(list(read_jsonl(INTERIM_DIR / "monitoring_protocols.jsonl")))if (INTERIM_DIR / "monitoring_protocols.jsonl").exists() else {}
    interim["treatment_recommendations"]= bucket_by_page(list(read_jsonl(INTERIM_DIR / "treatment_recommendations.jsonl"))) if (INTERIM_DIR / "treatment_recommendations.jsonl").exists() else {}
    interim["figures"]             = bucket_by_page(list(read_jsonl(INTERIM_DIR / "figures.jsonl")))             if (INTERIM_DIR / "figures.jsonl").exists() else {}
    return interim

def page_facts(page: int, interim: Dict[str, Dict[int, List[Dict[str, Any]]]]) -> str:
    lines = []
    for r in interim.get("diagnostic_criteria", {}).get(page, []):
        cond = r.get("name"); test = r.get("test_ref"); units = r.get("units")
        cm = r.get("comparator_min"); cmin = r.get("cutpoint_min")
        cmax = r.get("cutpoint_max"); cM = r.get("comparator_max")
        bits = [f"Condition={cond}", f"Test={test}", f"Units={units}"]
        if cmin is not None: bits.append(f"{cm or '≥'} {cmin}")
        if cmax is not None: bits.append(f"{cM or '≤'} {cmax}")
        lines.append("DIAGNOSTIC: " + " | ".join(bits))
    for r in interim.get("test_requirements", {}).get(page, []):
        lines.append(f"REQUIREMENT: Test={r.get('test_name')} | {r.get('requirement')} = {r.get('value')}")
    for r in interim.get("glycaemic_targets", {}).get(page, []):
        metric = r.get("metric"); u=r.get("units"); lb=r.get("lb"); ub=r.get("ub"); op=r.get("op"); val=r.get("value")
        if lb is not None and ub is not None:
            lines.append(f"TARGET: {metric} | {lb}-{ub} {u}")
        elif op and val is not None:
            lines.append(f"TARGET: {metric} | {op} {val} {u}")
    for r in interim.get("monitoring_protocols", {}).get(page, []):
        lines.append(f"MONITOR: {r.get('parameter')} = {r.get('value_text')} {r.get('units') or ''}".strip())
    for r in interim.get("treatment_recommendations", {}).get(page, []):
        lines.append(f"TREAT: [{r.get('setting')}] {r.get('recommendation')}")
    for r in interim.get("figures", {}).get(page, []):
        lines.append(f"FIGURE: type={r.get('figure_type')} caption={short(r.get('caption_text') or '')}")
    return "\n".join(lines[:40])

# ---------------- LLM extraction per chunk ----------------
def extract_from_chunk_llm(chunk: Dict[str, Any], schema: Dict[str, Any], facts: str,
                           provider: str, model: str, ollama_url: Optional[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    schema_brief = build_schema_brief(schema)
    sys_prompt = SYS_PROMPT.format(entity_types=", ".join(schema["entities"].keys()))
    page = page_of(chunk)
    user_prompt = USER_TEMPLATE.format(
        schema_brief=schema_brief,
        facts=facts or "(none found on this page)",
        page=page,
        chunk=text_of(chunk)[:1600]
    )
    if provider == "openai":
        content = call_openai(model or "gpt-4o-mini", sys_prompt, user_prompt)
    elif provider == "ollama":
        content = call_ollama(model or "llama3", sys_prompt, user_prompt, base_url=ollama_url)
    else:
        return [], [], 0.0

    data = clean_json_maybe(content)
    ents = data.get("entities", []) if isinstance(data, dict) else []
    rels = data.get("relations", []) if isinstance(data, dict) else []
    conf = float(data.get("confidence", 0.7)) if isinstance(data, dict) else 0.7

    for e in ents:
        e.setdefault("id", f"{e.get('type','ent')}_{abs(hash(json.dumps(e, sort_keys=True)))%10**9}")
        e["source_page"] = page
        e["source_quote"] = short(text_of(chunk))
        e["extract_method"] = "llm"
        e["confidence"] = conf

    for r in rels:
        r["source_page"] = page
        r["source_quote"] = short(text_of(chunk))
        r.setdefault("confidence", conf)
    return ents, rels, conf

# ---------------- Heuristic extraction (no model) ----------------
RE_RANGE_MMOL = re.compile(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*mmol\/?L", re.I)
RE_CMP_PERCENT = re.compile(r"(≥|<=|≤|>|<)\s*(\d+(?:\.\d+)?)\s*%", re.I)
RE_HBA1C = re.compile(r"\bHbA1c\b", re.I)
RE_POST = re.compile(r"post[- ]?prandial", re.I)
RE_FAST = re.compile(r"\bfasting\b|\bpre[- ]?prandial\b", re.I)
RE_TIR = re.compile(r"time[- ]in[- ]range|TIR", re.I)
RE_REC_HEAD = re.compile(r"\b(recommend|should|advise|consider|initiate|escalate|de[- ]?escalate)\b", re.I)

def extract_from_chunk_heuristic(chunk: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ents, rels = [], []
    text = text_of(chunk)
    page = page_of(chunk)

    # A) HbA1c % comparator
    if RE_HBA1C.search(text):
        for m in RE_CMP_PERCENT.finditer(text):
            comp, val = m.group(1), float(m.group(2))
            eid = f"tgt_{abs(hash((page,'hba1c',comp,val)))%10**9}"
            ents.append({
                "id": eid, "type":"GlycaemicTarget",
                "metric":"HbA1c","units":"%","op":comp,"value":val,
                "source_page": page, "source_quote": short(text),
                "extract_method":"heuristic","confidence":0.55
            })
            rels.append({"type":"HAS_TARGET", "from":"cond_diabetes", "to":eid})
            rels.append({"type":"APPLIES_TO_TEST", "from":eid, "to":"test_HbA1c"})

    # B) Fasting / post-prandial ranges in mmol/L
    for m in RE_RANGE_MMOL.finditer(text):
        lo, hi = float(m.group(1)), float(m.group(2))
        metric = "SMBG Fasting" if RE_FAST.search(text) else ("SMBG Post-prandial" if RE_POST.search(text) else None)
        if metric:
            eid = f"tgt_{abs(hash((page,metric,lo,hi)))%10**9}"
            ents.append({
                "id": eid, "type":"GlycaemicTarget",
                "metric":metric,"units":"mmol/L","lb":lo,"ub":hi,
                "source_page": page, "source_quote": short(text),
                "extract_method":"heuristic","confidence":0.5
            })
            rels.append({"type":"HAS_TARGET", "from":"cond_diabetes", "to":eid})
            test_ref = "test_FPG" if "Fasting" in metric else "test_Post-prandial Glucose"
            rels.append({"type":"APPLIES_TO_TEST", "from":eid, "to":test_ref})

    # C) CGM/TIR mentions -> simple protocol node
    if RE_TIR.search(text):
        pid = f"mp_{abs(hash((page,'tir',text[:60])))%10**9}"
        ents.append({
            "id": pid, "type":"MonitoringProtocol",
            "parameter":"CGM Time-in-Range (mention)", "value_text":None, "units":None,
            "source_page": page, "source_quote": short(text),
            "extract_method":"heuristic","confidence":0.45
        })
        rels.append({"type":"HAS_PROTOCOL", "from":"test_CGM", "to":pid})

    # D) Basic treatment recommendation catcher
    if RE_REC_HEAD.search(text) and len(text) > 60:
        rid = f"tr_{abs(hash((page,'rec',text[:80])))%10**9}"
        ents.append({
            "id": rid, "type":"TreatmentRecommendation",
            "setting":"General", "recommendation": text.strip()[:300],
            "source_page": page, "source_quote": short(text),
            "extract_method":"heuristic","confidence":0.4
        })
        rels.append({"type":"RECOMMENDS", "from":"cond_diabetes", "to":rid})

    # Seed local placeholders so rewiring works against canonical graph
    ents.extend([
        {"id":"cond_diabetes","type":"Condition","name":"Diabetes","source_page":page,"extract_method":"seed"},
        {"id":"test_HbA1c","type":"Test","name":"HbA1c","source_page":page,"extract_method":"seed"},
        {"id":"test_FPG","type":"Test","name":"FPG","source_page":page,"extract_method":"seed"},
        {"id":"test_Post-prandial Glucose","type":"Test","name":"Post-prandial Glucose","source_page":page,"extract_method":"seed"},
        {"id":"test_CGM","type":"Test","name":"CGM","source_page":page,"extract_method":"seed"},
    ])
    return ents, rels

# ---------------- Resolution & merge ----------------
def resolve_and_merge(all_ents: List[Dict[str, Any]],
                      all_rels: List[Dict[str, Any]],
                      canonical_idx, sec_idx) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    local_to_global: Dict[str, str] = {}
    out_entities: Dict[str, Dict[str, Any]] = {}
    out_relations: List[Dict[str, Any]] = []

    # Entities
    for e in all_ents:
        cand_id = resolve_llm_entity_to_canonical(e, sec_idx)
        if cand_id:
            local_to_global[e["id"]] = cand_id
            if cand_id not in out_entities:
                out_entities[cand_id] = canonical_idx["by_id"][cand_id]
        else:
            supp_id = f"llm_{e['id']}"
            local_to_global[e["id"]] = supp_id
            ee = dict(e)
            ee["id"] = supp_id
            ee["type"] = e.get("type", "Entity")
            out_entities[supp_id] = ee

    # Relations (rewire + dedupe)
    rel_seen = set()
    for r in all_rels:
        src_local = r.get("from") or r.get("src")
        dst_local = r.get("to") or r.get("dst")
        rtype = r.get("type")
        if not src_local or not dst_local or not rtype:
            continue
        src_global = local_to_global.get(src_local)
        dst_global = local_to_global.get(dst_local)
        if not src_global or not dst_global:
            continue
        key = (src_global, rtype, dst_global, tuple(sorted([(k,v) for k,v in r.items() if k not in ("from","to","src","dst","type") ])))
        if key in rel_seen:
            continue
        rel_seen.add(key)
        rr = {"src": src_global, "type": rtype, "dst": dst_global}
        for k, v in r.items():
            if k in ("from","to","src","dst","type"): continue
            rr[k] = v
        out_relations.append(rr)

    return list(out_entities.values()), out_relations

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai","ollama","none"], default=os.getenv("LLM_PROVIDER","none"))
    ap.add_argument("--model", default=os.getenv("LLM_MODEL",""))
    ap.add_argument("--limit", type=int, default=100000, help="max chunks to process")
    ap.add_argument("--pages", type=str, default="", help="comma-separated page filter (e.g., 19,22,41)")
    ap.add_argument("--ollama-url", type=str, default=os.getenv("OLLAMA_URL",""), help="override Ollama base URL")
    args = ap.parse_args()

    ensure_dirs()
    (OUTPUT_DIR / "kg-jsonl").mkdir(parents=True, exist_ok=True)

    schema = load_json(CONFIG_DIR / "schema.json")
    canonical_path = str((OUTPUT_DIR / "kg-jsonl" / "entities.jsonl"))
    canonical_idx = load_canonical_entities(canonical_path)
    sec_idx = build_secondary_indices(canonical_idx)

    interim = load_interim_facts()
    chunks = list(read_jsonl(INTERIM_DIR / "chunks.jsonl"))
    if args.pages:
        keep = set(int(x.strip()) for x in args.pages.split(",") if x.strip().isdigit())
        chunks = [c for c in chunks if page_of(c) in keep]
    chunks = chunks[: args.limit]

    all_ents, all_rels = [], []
    for i, ch in enumerate(chunks, start=1):
        page = page_of(ch)
        facts = page_facts(page, interim)
        try:
            if args.provider == "none":
                ents, rels = extract_from_chunk_heuristic(ch)
            else:
                ents, rels, _ = extract_from_chunk_llm(ch, schema, facts, args.provider, args.model, args.ollama_url or None)
        except RuntimeError as e:
            print(f"[error] {e}")
            break
        all_ents.extend(ents)
        all_rels.extend(rels)
        if i % 10 == 0:
            print(f"[{i}/{len(chunks)}] ents/rels so far: {len(all_ents)} {len(all_rels)}")

    merged_ents, merged_rels = resolve_and_merge(all_ents, all_rels, canonical_idx, sec_idx)

    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl", merged_ents)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl", merged_rels)
    print(f"[ok] LLM entities: {len(merged_ents)}  relations: {len(merged_rels)}")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl")

if __name__ == "__main__":
    main()
