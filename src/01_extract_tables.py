"""
Extract tables + infer diagnostic criteria structures for KG (v2.1)
------------------------------------------------------------------
Outputs:
  data/interim/tables/table_{page}_{i}.csv
  data/interim/tables/index.jsonl
  data/interim/diagnostic_criteria.jsonl   # NEW (if detected)

Now filters out:
  - Empty tables
  - Tables with only 1 non-empty row
  - Tables where all cells are NaN or blank
"""
from pathlib import Path
import re, csv, sys
from typing import List, Dict, Any
from _helpers import INTERIM_DIR, ensure_dirs, default_pdf_path, write_jsonl, short, mmolL_to_mgdl

# ---------- Helpers ----------
def sanitize_header(row: List[str]) -> List[str]:
    if not row:
        return []
    out, seen = [], set()
    for i, cell in enumerate(row):
        c = (cell or "").strip()
        c = re.sub(r"\s+", " ", c)
        c = re.sub(r"[^\w%/\-\(\) ]+", "", c)
        c = c or f"col_{i+1}"
        base = c
        k = 1
        while c.lower() in seen:
            k += 1
            c = f"{base}_{k}"
        seen.add(c.lower())
        out.append(c)
    return out


def write_csv(path: Path, rows: List[List[Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([(x if x is not None else "") for x in r])


# ---------- Extraction ----------
def extract_with_pdfplumber(pdf_path: Path):
    import pdfplumber
    items = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            idx = 0
            # --- pdfplumber.find_tables() ---
            try:
                found = page.find_tables() or []
            except Exception:
                found = []
            for t in found:
                try:
                    rows = t.extract() or []
                except Exception:
                    continue
                rows = [[(c or "").strip() for c in row] for row in rows]
                # ---- Skip empty / single-line tables ----
                n_rows = len([r for r in rows if any(r)])
                if n_rows <= 1:
                    continue
                # ---- Skip tables where all cells are empty ----
                if all(not any(r) for r in rows):
                    continue
                idx += 1
                header = sanitize_header(next((r for r in rows if any(r)), []))
                body = [r for r in rows[1:]] if len(rows) > 1 else []
                csv_path = INTERIM_DIR / "tables" / f"table_{pno}_{idx}.csv"
                write_csv(csv_path, [header] + body if header and body else rows)
                items.append({
                    "table_id": f"tbl_{pno}_{idx}",
                    "page_id": pno,
                    "method": "pdfplumber.find_tables",
                    "bbox": list(getattr(t, "bbox", [])) if getattr(t, "bbox", None) else None,
                    "csv": str(csv_path.relative_to(INTERIM_DIR))
                })
            # --- pdfplumber.extract_tables() ---
            try:
                rows_list = page.extract_tables() or []
            except Exception:
                rows_list = []
            for r_ix, rows in enumerate(rows_list, start=idx + 1):
                rows = [[(c or "").strip() for c in row] for row in rows]
                n_rows = len([r for r in rows if any(r)])
                if n_rows <= 1:
                    continue
                if all(not any(r) for r in rows):
                    continue
                header = sanitize_header(next((r for r in rows if any(r)), []))
                body = [r for r in rows[1:]] if len(rows) > 1 else []
                csv_path = INTERIM_DIR / "tables" / f"table_{pno}_{r_ix}.csv"
                write_csv(csv_path, [header] + body if header and body else rows)
                items.append({
                    "table_id": f"tbl_{pno}_{r_ix}",
                    "page_id": pno,
                    "method": "pdfplumber.extract_tables",
                    "bbox": None,
                    "csv": str(csv_path.relative_to(INTERIM_DIR))
                })
    return items


def extract_with_camelot(pdf_path: Path):
    try:
        import camelot
    except Exception:
        return []
    items = []
    for flavor in ["lattice", "stream"]:
        try:
            tables = camelot.read_pdf(str(pdf_path), pages="all", flavor=flavor)
        except Exception:
            continue
        for i, t in enumerate(tables, start=1):
            df = t.df
            n_rows, n_cols = df.shape
            # ---- Skip empty or single-line tables ----
            if n_rows <= 1 or df.dropna(how="all").empty:
                continue
            pno = int(t.parsing_report.get("page", -1)) if hasattr(t, "parsing_report") else -1
            csv_path = INTERIM_DIR / "tables" / f"table_camelot_{flavor}_{pno}_{i}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(csv_path, index=False, header=True)
            items.append({
                "table_id": f"tbl_cam_{flavor}_{pno}_{i}",
                "page_id": pno,
                "method": f"camelot.{flavor}",
                "bbox": None,
                "csv": str(csv_path.relative_to(INTERIM_DIR))
            })
    return items


# ---------- Diagnostic criteria parser ----------
def detect_and_emit_criteria(tables_index: List[Dict[str, Any]]):
    from csv import reader
    RX_MMOL = re.compile(r"(\d+(?:\.\d+)?)\s*mmol\/?L", re.I)
    RX_MGDL = re.compile(r"(\d+(?:\.\d+)?)\s*mg\/?dL", re.I)
    RX_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%", re.I)
    out = []

    for item in tables_index:
        csv_rel = item["csv"]
        csv_path = INTERIM_DIR / csv_rel
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(reader(f))
        except Exception:
            continue
        text_table = "\n".join([" | ".join(r) for r in rows])
        if not re.search(r"(IFG|IGT|HbA1c|fasting plasma glucose|OGTT|diagnos)", text_table, re.I):
            continue
        authority = "WHO/ADA" if re.search(r"\bWHO\b|\bADA\b", text_table) else "WHO/ADA"
        def entry(name, test, status, units, minv=None, maxv=None, ge=None):
            out.append({
                "authority": authority,
                "name": name,
                "test_ref": test,
                "status": status,
                "units": units,
                "cutpoint_min": float(minv) if minv is not None else None,
                "cutpoint_max": float(maxv) if maxv is not None else None,
                "comparator_min": "≥" if ge else None,
                "comparator_max": None,
                "table_id": item["table_id"],
                "page_id": item["page_id"]
            })
        # Diabetes thresholds
        if re.search(r"FPG.*7\.0.*mmol|126.*mg/dL", text_table, re.I):
            entry("Diabetes", "FPG", "established", "mmol/L", ge=7.0, minv=7.0)
        if re.search(r"2.*11\.1.*mmol|200.*mg/dL", text_table, re.I):
            entry("Diabetes", "2h OGTT", "established", "mmol/L", ge=11.1, minv=11.1)
        if re.search(r"HbA1c.*6\.5\s*%", text_table, re.I):
            entry("Diabetes", "HbA1c", "established", "%", ge=6.5, minv=6.5)
        # Intermediate hyperglycaemia
        if re.search(r"IFG.*6\.1.*6\.9", text_table, re.I):
            entry("IFG", "FPG", "established", "mmol/L", minv=6.1, maxv=6.9)
        if re.search(r"IGT.*7\.8.*11\.0", text_table, re.I):
            entry("IGT", "2h OGTT", "established", "mmol/L", minv=7.8, maxv=11.0)
        if re.search(r"HbA1c.*5\.7.*6\.4", text_table, re.I):
            entry("Prediabetes (HbA1c)", "HbA1c", "established", "%", minv=5.7, maxv=6.4)
    if out:
        write_jsonl(INTERIM_DIR / "diagnostic_criteria.jsonl", out)
        print(f"[ok] diagnostic criteria rows: {len(out)}")


# ---------- Main ----------
def main(pdf_path: Path = None):
    ensure_dirs()
    pdf_path = pdf_path or default_pdf_path()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    items = []
    try:
        items += extract_with_pdfplumber(pdf_path)
    except Exception as e:
        print("[warn] pdfplumber failed:", e)

    items += extract_with_camelot(pdf_path)

    out_index = INTERIM_DIR / "tables" / "index.jsonl"
    write_jsonl(out_index, items)
    kept = len(items)
    print(f"[ok] tables extracted and kept: {kept}")
    print(" index ->", out_index)

    detect_and_emit_criteria(items)


if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(pdf)
