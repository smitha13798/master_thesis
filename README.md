# KG Starter for IDF Guidelines (Beginner Friendly)

                                               * IDF Guidelines (PDF) *
                                     |
                                     v
                    +----------------+----------------+
                    |            00_parse_pdf.py      |
                    |  - pages.jsonl  - sections.jsonl|
                    |  - chunks.jsonl - captions.jsonl|
                    |  - meta.json    - raw_text.txt  |
                    +----------------+----------------+
                                     |
             +-----------------------+-----------------------+
             |                                               |
             v                                               v
 +---------------------------+                   +---------------------------+
 |     01_extract_tables.py  |                   | 02_extract_images_figures |
 |  -> tables/*.csv          |                   |  -> figures/*.jpeg        |
 |  -> diagnostic_criteria   |                   |  -> figures.jsonl         |
 |  -> glycaemic_targets     |                   |  -> index.jsonl           |
 |  -> monitoring_protocols  |                   +---------------------------+
 |  -> treatment_recommend.  |
 +-------------+-------------+
               |
               v
      +--------+--------------------------------------+
      |           01b_structure_tables.py             |
      |  -> diagnostic_criteria.jsonl                |
      |  -> glycaemic_targets.jsonl                  |
      |  -> monitoring_protocols.jsonl               |
      |  -> treatment_recommendations.jsonl          |
      +---------------------------+------------------+
                                  |
                                  v
                 +----------------+----------------+
                 | 04_rule_extract_targets_...     |
                 |  (Rule-based KG from tables)    |
                 |  -> outputs/kg-jsonl/           |
                 |     - entities.jsonl            |
                 |     - relations.jsonl           |
                 +----------------+----------------+
                                  |
                                  v
                 +----------------+----------------+
                 | 05_llm_extract_relations.py     |
                 |  (Prose enrichment via LLM/heur.)|
                 |   --provider ollama              |
                 |   --model qwen2.5:3b-instruct    |
                 |  -> llm_entities.jsonl           |
                 |  -> llm_relations.jsonl          |
                 +----------------+----------------+
                                  |
                                  v
                 +----------------+----------------+
                 | 06_normalize_and_dedupe.py      |
                 |  (merge + aliases + units +     |
                 |   dedupe + provenance merge)    |
                 |  -> entities_normalized.jsonl    |
                 |  -> relations_normalized.jsonl   |
                 +----------------+----------------+
                                  |
                                  v
                 +----------------+----------------+
                 |   07_build_kg_jsonl.py          |
                 |   (validation + final KG)        |
                 |  -> entities.jsonl               |
                 |  -> relations.jsonl              |
                 |  -> reports/07_validation_report |
                 +----------------+----------------+
                                  |
                                  v
        +-------------------------+--------------------------+
        |                   08_load_to_neo4j.py              |
        |  -> outputs/cypher/load_entities.cypher            |
        |  -> outputs/cypher/load_relations.cypher           |
        |  (optional --apply: push to Neo4j)                 |
        +-------------------------+--------------------------+
                                  |
                                  v
        +-------------------------+--------------------------+
        |               09_verify_and_visualize.py           |
        |  -> outputs/cypher/verify.cypher                   |
        |  -> Run queries in Neo4j Browser / Bloom           |
        +----------------------------------------------------+



This repo walks you through building a **Knowledge Graph (KG)** from a single PDF (the IDF Type 2 Diabetes guidelines). It includes:
- A minimal **schema**
- A **layout-aware parser** for sections and tables
- Simple **rule-based extraction** (targets & diagnostic criteria)
- An **LLM extraction stub** (you can wire your favorite LLM later)
- A **Neo4j** loader and example Cypher queries

> Start small, see data flow end-to-end, then iterate.

---

## 0) Setup

1. **Install Python 3.10+** and Neo4j (Desktop or Server). Create a DB (say `idfkg`).
2. Create and activate a virtualenv, then install deps:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure `config/config.yaml` (Neo4j URI/user/pass, and path to your PDF).
   - If you’re using the uploaded file path here, it’s `/mnt/data/IDF.pdf`.

> Tip: If you don't want LLMs yet, skip any step mentioning `llm_stub`—the rules already give you useful nodes/edges.

---

## 1) Quickstart: end-to-end

```bash
# 1) Parse PDF to structured JSON (blocks + naive table hints)
python -m src.parser.parse_pdf --config config/config.yaml

# 2) Extract entities/relations with rules (SMBG targets, diagnostic criteria, rec blocks)
python -m src.extract.rules --config config/config.yaml --parsed data/parsed.jsonl --out data/extracted_rules.json

# 3) (Optional) Run LLM extraction pass per section/table row (adds more relations)
python -m src.extract.llm_stub --config config/config.yaml --parsed data/parsed.jsonl --out data/extracted_llm.json

# 4) Load into Neo4j (merges rules + llm outputs if both exist)
python -m src.graph.neo4j_loader --config config/config.yaml --in_rules data/extracted_rules.json --in_llm data/extracted_llm.json

# 5) Sanity-check queries (open tests/sample_cypher.cypher or use Browser)
```

Open Neo4j Browser and try:
```cypher
MATCH (t:Target) RETURN t LIMIT 25;
MATCH (r:Recommendation)-[:TARGETS]->(t:Target) RETURN r,t LIMIT 25;
MATCH (i:Intervention)-[:IMPROVES]->(o:Outcome) RETURN i,o LIMIT 25;
```

---

## 2) Project structure

```
kg-idf-starter/
├── config/
│   └── config.yaml
├── data/                    # outputs generated here
├── src/
│   ├── parser/
│   │   └── parse_pdf.py
│   ├── extract/
│   │   ├── schema.py
│   │   ├── rules.py
│   │   └── llm_stub.py
│   └── graph/
│       └── neo4j_loader.py
├── tests/
│   └── sample_cypher.cypher
├── requirements.txt
└── README.md
```

---

## 3) Notes

- **Provenance**: every node/edge carries `source_page` and an optional `source_quote` so answers can be traced to the PDF.
- **Care levels**: we pre-create `Optimal` and `Basic` as `(:CareLevel)` nodes.
- **Extend**: add spaCy or ontology mapping when you’re ready. Keep the JSON interfaces stable so your loader doesn’t change.
