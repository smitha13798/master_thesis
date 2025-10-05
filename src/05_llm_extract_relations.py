"""
05_llm_extract_relations.py
LLM-assisted extraction of Recommendations and relations from chunks.
Reads:
  data/interim/chunks.jsonl
  config/schema.json
Writes:
  outputs/kg-jsonl/llm_entities.jsonl
  outputs/kg-jsonl/llm_relations.jsonl

Run:
  # dry-run (no API calls, just scaffold files)
  python src/05_llm_extract_relations.py --provider none

  # OpenAI (requires OPENAI_API_KEY)
  python src/05_llm_extract_relations.py --provider openai --model gpt-4o-mini

  # Ollama (local LLM, defaults to llama3)
  python src/05_llm_extract_relations.py --provider ollama --model llama3
"""
import os, sys, json, argparse, re
from typing import Dict, Any, List, Tuple
from _helpers import CONFIG_DIR, INTERIM_DIR, OUTPUT_DIR, ensure_dirs, load_json, read_jsonl, write_jsonl, short

# ---------------- Prompt scaffolding ----------------
def build_schema_brief(schema: Dict[str, Any]) -> str:
    ents = ", ".join(schema["entities"].keys())
    rels = ", ".join(schema["validation"]["allowed_relationships"])
    return f"Entities: {ents}\nRelations: {rels}"

SYS_PROMPT = """You are an expert information extractor. 
Extract a knowledge graph from the text according to the SCHEMA. 
Return STRICT JSON with keys: entities (list), relations (list), source (page,start_char,end_char), confidence (0..1).
- Entities MUST include an 'id' unique within this chunk and a 'type' from the schema.
- Use only these types: {entity_types}
- Relations MUST include 'type' (from schema) and 'from'/'to' referencing entity IDs.
- Include short 'source_quote' where possible (<= 180 chars). DO NOT include markdown fences.
Example output:
{{
  "entities": [
    {{"id":"rec_1","type":"Recommendation","text":"General HbA1c target 7.0%","care_level":"both"}},
    {{"id":"t_1","type":"Target","metric":"HbA1c","comparator":"≤","value":7.0,"units":"%"}}
  ],
  "relations":[
    {{"type":"TARGETS","from":"rec_1","to":"t_1"}}
  ],
  "source":{{"page":42,"start_char":0,"end_char":200}},
  "confidence":0.82
}}
"""

USER_TEMPLATE = """SCHEMA
{schema_brief}

TEXT (page={page})
{chunk}

Return ONLY JSON."""

def clean_json_maybe(s: str) -> Dict[str, Any]:
    # Strip markdown code fences and attempt to parse JSON
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
    # Find first { and last } to reduce chatty preambles
    m1 = s.find("{")
    m2 = s.rfind("}")
    s2 = s[m1:m2+1] if (m1 != -1 and m2 != -1) else s
    try:
        return json.loads(s2)
    except Exception:
        return {}

# ---------------- LLM backends ----------------
def call_openai(model: str, system: str, user: str, temperature: float = 0.0, timeout: int = 120) -> str:
    # Uses the modern OpenAI SDK (>=1.0)
    from openai import OpenAI, RateLimitError, APIError
    client = OpenAI()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=temperature,
        )
        return resp.choices[0].message.content
    except RateLimitError as e:
        raise RuntimeError("OpenAI rate limit / insufficient quota.") from e
    except APIError as e:
        raise RuntimeError(f"OpenAI API error: {e}") from e

def call_ollama(model: str, system: str, user: str, temperature: float = 0.0, timeout: int = 120) -> str:
    import os, time, requests, json as _json
    base = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    url = base if base.endswith("/api/chat") else base + "/api/chat"

    # allow overrides via env; set sane defaults for CPU-only laptops
    timeout = int(os.getenv("OLLAMA_TIMEOUT", str(timeout)))          # e.g., 600
    num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))         # limit output tokens
    keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "10m")                # keep model warm
    retries = int(os.getenv("OLLAMA_RETRIES", "3"))
    backoff = float(os.getenv("OLLAMA_BACKOFF", "5"))

    payload = {
        "model": model or "llama3",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "options": {"temperature": temperature, "num_predict": num_predict},
        "keep_alive": keep_alive,
        "stream": False
    }

    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            if isinstance(data, dict):
                msg = (data.get("message") or {}).get("content")
                if msg:
                    return msg
                if data.get("choices"):
                    return (data["choices"][0].get("message") or {}).get("content", "")
                return _json.dumps(data)
            return str(data)
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            last_err = e
            if attempt < retries:
                print(f"[warn] Ollama {type(e).__name__} on attempt {attempt}/{retries}; retrying in {backoff}s...")
                time.sleep(backoff)
                continue
            print(f"[error] Ollama request failed after {retries} attempts: {e}")
            # Return empty so the pipeline continues (this chunk yields no ents/rels)
            return ""
    # Shouldn't reach here
    return ""


def extract_from_chunk(chunk: Dict[str, Any], schema: Dict[str, Any], provider: str, model: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    schema_brief = build_schema_brief(schema)
    sys_prompt = SYS_PROMPT.format(entity_types=", ".join(schema["entities"].keys()))
    user_prompt = USER_TEMPLATE.format(schema_brief=schema_brief, page=chunk["source"]["page"], chunk=chunk["text"][:1500])

    if provider == "openai":
        content = call_openai(model or "gpt-4o-mini", sys_prompt, user_prompt)
    elif provider == "ollama":
        content = call_ollama(model or "llama3", sys_prompt, user_prompt)
    else:
        # Dry-run: produce no entities/relations
        return [], [], 0.0

    data = clean_json_maybe(content)
    ents = data.get("entities", []) if isinstance(data, dict) else []
    rels = data.get("relations", []) if isinstance(data, dict) else []
    conf = float(data.get("confidence", 0.7)) if isinstance(data, dict) else 0.7

    # decorate entities with provenance
    for e in ents:
        e.setdefault("id", f"{e.get('type','ent')}_{abs(hash(e.get('text','')+e.get('metric','')+e.get('name','')))%10**9}")
        e["source_page"] = chunk["source"]["page"]
        e["source_quote"] = short(chunk["text"])
        e["extract_method"] = "llm"
        e["confidence"] = conf

    # Keep relations with local IDs; resolve endpoints in later steps
    for r in rels:
        r["source_page"] = chunk["source"]["page"]
        r["source_quote"] = short(chunk["text"])
        r.setdefault("confidence", conf)

    return ents, rels, conf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["openai","ollama","none"], default=os.getenv("LLM_PROVIDER","none"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL",""))
    parser.add_argument("--limit", type=int, default=100000, help="max chunks to process")
    args = parser.parse_args()

    ensure_dirs()
    schema = load_json(CONFIG_DIR / "schema.json")
    chunks = list(read_jsonl(INTERIM_DIR / "chunks.jsonl"))[: args.limit]

    all_ents, all_rels = [], []
    for i, ch in enumerate(chunks, start=1):
        try:
            ents, rels, _ = extract_from_chunk(ch, schema, args.provider, args.model)
        except RuntimeError as e:
            print(f"[error] {e}")
            break
        all_ents.extend(ents)
        all_rels.extend(rels)
        if i % 10 == 0:
            print(f"[{i}/{len(chunks)}] ents+rels so far:", len(all_ents), len(all_rels))

    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl", all_ents)
    write_jsonl(OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl", all_rels)
    print(f"[ok] LLM entities: {len(all_ents)}  relations: {len(all_rels)}")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "llm_entities.jsonl")
    print(" ->", OUTPUT_DIR / "kg-jsonl" / "llm_relations.jsonl")

if __name__ == "__main__":
    main()
