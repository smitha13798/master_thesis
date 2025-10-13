"""
Post-process extracted table CSVs into structured JSONL files for the KG.
Adds robust treatment_recommendations parsing.
Now also FILTERS glycaemic targets to keep only numeric target rows.

Inputs (from 01_extract_tables.py):
  data/interim/tables/index.jsonl
  data/interim/tables/table_{page}_{i}.csv

Outputs:
  data/interim/test_requirements.jsonl
  data/interim/glycaemic_targets.jsonl        # filtered to numeric targets only
  data/interim/monitoring_protocols.jsonl
  data/interim/treatment_recommendations.jsonl
"""

from pathlib import Path
import re, csv, json
from typing import Dict, Any, List, Optional, Tuple

from _helpers import INTERIM_DIR, write_jsonl

TABLES_DIR = INTERIM_DIR / "tables"
INDEX_PATH = TABLES_DIR / "index.jsonl"

# --------- tiny utils ----------
def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

def read_csv_rows(path: Path) -> List[List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        rows = [[(c or "").strip() for c in row] for row in r]
    # drop completely empty rows
    rows = [row for row in rows if any(cell for cell in row)]
    return rows

def as_txt(rows: List[List[str]]) -> str:
    return "\n".join([" | ".join(row) for row in rows])

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def parse_range(cell: str):
    """Return (lb, ub, units) if cell contains 'a–b unit'."""
    c = cell.replace("—", "–").replace("-", "–")
    m = re.search(r"(\d+(?:\.\d+)?)\s*[––-]\s*(\d+(?:\.\d+)?)\s*(mmol\/?L|mg\/?dL|%)", c, flags=re.I)
    if m:
        lb, ub, units = float(m.group(1)), float(m.group(2)), m.group(3).replace(" ", "")
        return lb, ub, units
    return None

def parse_cmp(cell: str):
    """Return (op, value, units) if cell contains '≥ x unit'."""
    m = re.search(r"(≤|>=|≥|<|>)\s*(\d+(?:\.\d+)?)\s*(mmol\/?L|mg\/?dL|%)", cell, flags=re.I)
    if m:
        op = "≥" if m.group(1) in (">=", "≥") else m.group(1)
        return op, float(m.group(2)), m.group(3).replace(" ", "")
    return None

def split_bullets(text: str) -> List[str]:
    """
    Split a cell with bullets into individual lines, keeping order.
    Bullets we consider: '•', '-', '–', '—', '·' and numbered '(1) ...'
    """
    t = (text or "").strip()
    if not t:
        return []
    # normalize bullet separators
    t = t.replace("•", "\n• ").replace("·", "\n• ").replace("–", "\n- ").replace("—", "\n- ")
    # split by lines that start with bullets or numbers
    parts = [norm(p) for p in re.split(r"\n+", t) if p.strip()]
    out = []
    for p in parts:
        # expand inline semicolons into items if they look like a list
        if ";" in p and len(p) > 60:
            segs = [norm(x) for x in p.split(";") if x.strip()]
            out.extend(segs)
        else:
            out.append(p)
    # strip any leading bullet markers
    out = [re.sub(r"^(\u2022|[-•]\s*|\(\d+\)\s*)", "", x).strip() for x in out if x]
    return [x for x in out if x]

def is_setting_like(text: str) -> bool:
    """
    Identify 'setting' labels like 'At diagnosis', 'Follow-up', 'If HbA1c above target', etc.
    """
    t = text.lower()
    if not t:
        return False
    keywords = [
        "at diagnosis", "follow-up", "follow up", "review", "if ", "when ",
        "after", "before", "initiation", "escalation", "de-escalation",
        "insulin", "non-insulin", "pharmacotherapy", "intolerant", "contraindicated"
    ]
    return any(k in t for k in keywords) or bool(re.match(r"^[A-Z].{0,80}$", text))

def guess_page_group(page_id: int, text: str) -> str:
    """
    Heuristic page-based classification with keyword fallback.
    """
    t = text.lower()
    # Primary: known pages from your dataset
    if page_id in (22,):
        return "test_req"
    if page_id in (41,):
        return "gly_target"
    if page_id in (42,):
        return "monitoring"
    if page_id in (35, 51):
        return "treatment"

    # Fallback by keywords
    if ("fasting required" in t or "pre-analytic" in t or "convenience" in t):
        return "test_req"
    if ("fasting and pre-prandial" in t or "post-prandial" in t or "target" in t):
        return "gly_target"
    if ("cgm" in t or "continuous glucose" in t or "time in range" in t or "days" in t):
        return "monitoring"
    if ("at diagnosis" in t or "follow-up" in t or "follow up" in t or "review" in t
        or "pharmacotherapy" in t or "non-insulin" in t or "insulin" in t
        or "escalation" in t or "de-escalation" in t or "if " in t):
        return "treatment"
    return "other"

# --------- builders ----------
def build_test_requirements(item: Dict[str, Any], rows: List[List[str]]) -> List[Dict[str, Any]]:
    """
    Expect rows like:
      Fasting required | Yes | Yes | No
      Test names align to columns (often header row names the tests).
    We output one JSON object per (requirement x test).
    """
    out = []
    if not rows:
        return out
    header = rows[0]
    body = rows[1:] if len(rows) > 1 else []
    if len(header) < 3 or not body:
        return out

    tests = header[1:]  # columns 1..N are test names (e.g., FPG, 2h OGTT, HbA1c)
    for r in body:
        label = norm(r[0]) if r else ""
        for i, test in enumerate(tests, start=1):
            if i >= len(r):
                continue
            value = norm(r[i])
            if not value:
                continue
            out.append({
                "table_id": item["table_id"],
                "page_id": item["page_id"],
                "requirement": label,        # e.g., "Fasting required", "Pre-analytic stability"
                "test_name": norm(test),     # e.g., "FPG", "2 h OGTT", "HbA1c"
                "value": value               # e.g., "Yes", "Good", "No"
            })
    return out

def build_glycaemic_targets(item: Dict[str, Any], rows: List[List[str]]) -> List[Dict[str, Any]]:
    """
    Expect rows like:
      Fasting and pre-prandial glucose | 4.0–8.0 mmol/L | (maybe notes)
      Post-prandial ...                | ≤10.0 mmol/L
    """
    out = []
    header = rows[0] if rows else []
    body = rows[1:] if len(rows) > 1 else []
    for r in body:
        if not r: 
            continue
        metric = norm(r[0] if len(r) > 0 else "")
        val_cell = " ".join(r[1:3]) if len(r) > 1 else ""
        rng = parse_range(val_cell)
        cmpv = parse_cmp(val_cell)
        o = {
            "table_id": item["table_id"],
            "page_id": item["page_id"],
            "metric": metric,
            "units": None,
            "lb": None,
            "ub": None,
            "op": None,
            "value": None,
            "raw": " | ".join(r)
        }
        if rng:
            lb, ub, units = rng
            o.update({"units": units, "lb": lb, "ub": ub})
        elif cmpv:
            op, val, units = cmpv
            o.update({"units": units, "op": op, "value": val})
        out.append(o)
    return out

def build_monitoring_protocols(item: Dict[str, Any], rows: List[List[str]]) -> List[Dict[str, Any]]:
    """
    Expect rows like:
      Number of days of CGM | 14 days
      % time in range target | 70%
    We'll store key/value (plus units if obvious).
    """
    out = []
    body = rows[1:] if len(rows) > 1 else rows
    for r in body:
        if not r:
            continue
        key = norm(r[0])
        val = norm(" ".join(r[1:])) if len(r) > 1 else ""
        units = None
        m_days = re.search(r"(\d+)\s*days?", val, flags=re.I)
        m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", val)
        if m_days:
            units = "days"
        elif m_pct:
            units = "%"
        out.append({
            "table_id": item["table_id"],
            "page_id": item["page_id"],
            "parameter": key,
            "value_text": val,
            "units": units
        })
    return out

# ---------- Treatment recommendations (robust) ----------
def _transpose_if_wide_matrix(rows: List[List[str]]) -> List[List[str]]:
    """
    If header looks like multiple 'setting' columns (e.g., 'At diagnosis' | 'Follow-up' | 'If ...'),
    we transpose to get (setting, recommendation) per row.
    """
    if not rows or not rows[0]:
        return rows
    header = [norm(c) for c in rows[0]]
    if sum(1 for h in header if is_setting_like(h)) >= 2:
        cols = max(len(r) for r in rows)
        padded = [r + [""] * (cols - len(r)) for r in rows]
        transposed = list(map(list, zip(*padded)))
        # Build from original header + column cells
        out = [["Setting", "Recommendation"]]
        for j, head in enumerate(header):
            if not is_setting_like(head):
                continue
            body_text = []
            for r in rows[1:]:
                if j < len(r) and r[j].strip():
                    body_text.append(r[j].strip())
            rec = norm(" ".join(body_text))
            out.append([head, rec])
        return out
    return rows

def _merge_continuations(rows: List[List[str]]) -> List[List[str]]:
    """
    Merge continuation rows where first cell is empty.
    """
    if not rows:
        return rows
    merged = [rows[0]]
    for r in rows[1:]:
        if (len(r) >= 2) and (not r[0].strip()) and any(x.strip() for x in r[1:]):
            prev = merged[-1]
            tail = " ".join(x for x in r[1:] if x.strip())
            if len(prev) == 1:
                prev.append(tail)
            else:
                prev[-1] = norm(f"{prev[-1]} {tail}".strip())
        else:
            merged.append(r)
    return merged

def build_treatment_recommendations(item: Dict[str, Any], rows: List[List[str]]) -> List[Dict[str, Any]]:
    out = []
    if not rows:
        return out
    rows = _merge_continuations(rows)
    rows = _transpose_if_wide_matrix(rows)
    header = rows[0] if rows else []
    body = rows[1:] if len(rows) > 1 else []
    orientation_a = any(is_setting_like(norm(r[0])) for r in body if r and len(r) >= 2)
    if orientation_a:
        for r in body:
            if not r:
                continue
            setting = norm(r[0]) if len(r) > 0 else ""
            if not setting or not is_setting_like(setting):
                continue
            rec_text = norm(" ".join(r[1:])) if len(r) > 1 else ""
            items = split_bullets(rec_text) or ([rec_text] if rec_text else [])
            for it in items:
                if not it:
                    continue
                out.append({
                    "table_id": item["table_id"],
                    "page_id": item["page_id"],
                    "setting": setting,
                    "recommendation": it
                })
        return out
    header_norm = [norm(h) for h in header]
    setting_cols: List[Tuple[int, str]] = [(j, h) for j, h in enumerate(header_norm) if is_setting_like(h)]
    if setting_cols:
        for j, setting in setting_cols:
            col_texts = []
            for r in body:
                if j < len(r) and r[j].strip():
                    col_texts.append(r[j].strip())
            rec_text = norm(" ".join(col_texts))
            items = split_bullets(rec_text) or ([rec_text] if rec_text else [])
            for it in items:
                if not it:
                    continue
                out.append({
                    "table_id": item["table_id"],
                    "page_id": item["page_id"],
                    "setting": setting,
                    "recommendation": it
                })
        return out
    for r in body:
        if not r:
            continue
        setting = norm(r[0]) if len(r) > 0 else ""
        rec_text = norm(" ".join(r[1:])) if len(r) > 1 else ""
        if not setting and not rec_text:
            continue
        for it in split_bullets(rec_text) or ([rec_text] if rec_text else []):
            if not it:
                continue
            out.append({
                "table_id": item["table_id"],
                "page_id": item["page_id"],
                "setting": setting,
                "recommendation": it
            })
    return out

# --------- numeric target filtering helpers ----------
NON_TARGET_METRIC_PATTERNS = [
    r"\bdefinition\b",
    r"\bscope\b",
    r"\btarget audience\b",
    r"\boptions for screening\b",
    r"\bnotes?\b",
]

def is_non_target_metric(metric: str) -> bool:
    t = (metric or "").lower()
    return any(re.search(p, t) for p in NON_TARGET_METRIC_PATTERNS)

def has_numeric(row: Dict[str, Any]) -> bool:
    """Keep rows that have either a range (lb & ub) or a comparator (op & value)."""
    return (row.get("lb") is not None and row.get("ub") is not None) or \
           (row.get("op") is not None and row.get("value") is not None)

# --------- main pipeline ----------
def main():
    if not INDEX_PATH.exists():
        raise SystemExit(f"Missing table index: {INDEX_PATH}")

    test_reqs, gly_targets, monitors, treatments = [], [], [], []

    for item in read_jsonl(INDEX_PATH):
        csv_rel = item.get("csv")
        page_id = int(item.get("page_id", -1))
        if not csv_rel or page_id < 0:
            continue
        csv_path = INTERIM_DIR / csv_rel
        if not csv_path.exists():
            csv_path = TABLES_DIR / Path(csv_rel).name
            if not csv_path.exists():
                continue

        rows = read_csv_rows(csv_path)
        if len(rows) <= 1:
            continue

        txt = as_txt(rows).lower()
        group = guess_page_group(page_id, txt)

        if group == "test_req":
            test_reqs += build_test_requirements(item, rows)
        elif group == "gly_target":
            gly_targets += build_glycaemic_targets(item, rows)
        elif group == "monitoring":
            monitors += build_monitoring_protocols(item, rows)
        elif group == "treatment":
            treatments += build_treatment_recommendations(item, rows)

    # --- FILTER glycaemic targets to numeric rows only ---
    if gly_targets:
        before = len(gly_targets)
        gly_targets = [
            r for r in gly_targets
            if not is_non_target_metric(r.get("metric", "")) and has_numeric(r)
        ]
        after = len(gly_targets)
        print(f"[filter] glycaemic targets: kept {after}/{before} numeric rows")

    # Deduplicate
    def dedupe(dicts: List[Dict[str, Any]], key_fields: List[str]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for d in dicts:
            k = tuple(d.get(kf) for kf in key_fields)
            if k in seen:
                continue
            seen.add(k)
            out.append(d)
        return out

    test_reqs = dedupe(test_reqs, ["table_id", "page_id", "requirement", "test_name", "value"])
    gly_targets = dedupe(gly_targets, ["table_id", "page_id", "metric", "units", "lb", "ub", "op", "value"])
    monitors = dedupe(monitors, ["table_id", "page_id", "parameter", "value_text", "units"])
    treatments = dedupe(treatments, ["table_id", "page_id", "setting", "recommendation"])

    if test_reqs:
        write_jsonl(INTERIM_DIR / "test_requirements.jsonl", test_reqs)
        print(f"[ok] test requirements: {len(test_reqs)}")

    if gly_targets:
        write_jsonl(INTERIM_DIR / "glycaemic_targets.jsonl", gly_targets)
        print(f"[ok] glycaemic targets: {len(gly_targets)}")
    else:
        print("[warn] glycaemic targets: none kept after filtering (check page/keyword heuristics)")

    if monitors:
        write_jsonl(INTERIM_DIR / "monitoring_protocols.jsonl", monitors)
        print(f"[ok] monitoring protocols: {len(monitors)}")

    if treatments:
        write_jsonl(INTERIM_DIR / "treatment_recommendations.jsonl", treatments)
        print(f"[ok] treatment recommendations: {len(treatments)}")
    else:
        print("[info] no treatment recommendations detected; consider adjusting page heuristics/keywords.")

if __name__ == "__main__":
    main()
