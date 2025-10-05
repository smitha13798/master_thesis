"""
01_extract_tables.py
Extracts tables from the PDF into CSVs and writes an index with provenance.
Outputs:
  data/interim/tables/table_{page}_{i}.csv
  data/interim/tables/index.jsonl
Notes:
  - Uses pdfplumber if available (preferred). Attempts both .find_tables() and .extract_tables().
  - Falls back to camelot if installed (requires Ghostscript for lattice mode).
"""
from pathlib import Path
import re, csv, io, sys
from typing import List, Dict, Any
from _helpers import INTERIM_DIR, DATA_DIR, CONFIG_DIR, ensure_dirs, default_pdf_path, write_jsonl, load_yaml, short

def sanitize_header(row: List[str]) -> List[str]:
    if not row: return []
    out = []
    seen = set()
    for i, cell in enumerate(row):
        c = (cell or "").strip()
        c = re.sub(r"\s+", " ", c)
        c = re.sub(r"[^\w%/\-\(\) ]+", "", c)
        c = c or f"col_{i+1}"
        # avoid duplicates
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

def extract_with_pdfplumber(pdf_path: Path):
    import pdfplumber
    items = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            # Strategy A: find_tables() to get bbox + structured cells
            try:
                found = page.find_tables()
            except Exception:
                found = []
            idx = 0
            for t in found or []:
                try:
                    rows = t.extract()
                except Exception:
                    continue
                rows = [[(c or "").strip() for c in row] for row in rows or []]
                if not rows or all(not any(r) for r in rows): 
                    continue
                idx += 1
                csv_path = INTERIM_DIR / "tables" / f"table_{pno}_{idx}.csv"
                # Try to use first non-empty row as header
                header = sanitize_header(next((r for r in rows if any(r)), []))
                body = [r for r in rows[1:]] if header and rows else rows
                if header and body and len(header) == len(body[0]):
                    write_csv(csv_path, [header] + body)
                else:
                    write_csv(csv_path, rows)
                items.append({
                    "table_id": f"tbl_{pno}_{idx}",
                    "page_id": pno,
                    "method": "pdfplumber.find_tables",
                    "bbox": list(t.bbox) if getattr(t, "bbox", None) else None,
                    "csv": str(csv_path.relative_to(INTERIM_DIR))
                })

            # Strategy B: extract_tables() as a fallback per page
            # (works for stream-like tables; bbox not available)
            try:
                rows_list = page.extract_tables()
                # put a reasonable cap
                rows_list = rows_list[:10] if rows_list else []
            except Exception:
                rows_list = []
            for r_ix, rows in enumerate(rows_list, start=idx+1):
                rows = [[(c or "").strip() for c in row] for row in rows or []]
                if not rows or all(not any(r) for r in rows): 
                    continue
                csv_path = INTERIM_DIR / "tables" / f"table_{pno}_{r_ix}.csv"
                header = sanitize_header(next((r for r in rows if any(r)), []))
                body = [r for r in rows[1:]] if header and rows else rows
                if header and body and len(header) == len(body[0]):
                    write_csv(csv_path, [header] + body)
                else:
                    write_csv(csv_path, rows)
                items.append({
                    "table_id": f"tbl_{pno}_{r_ix}",
                    "page_id": pno,
                    "method": "pdfplumber.extract_tables",
                    "bbox": None,
                    "csv": str(csv_path.relative_to(INTERIM_DIR))
                })
    return items

def extract_with_camelot(pdf_path: Path):
    # Optional: requires camelot-py and dependencies
    try:
        import camelot
    except Exception:
        return []
    # 'stream' tends to work more generally; try both
    items = []
    for flavor in ["lattice", "stream"]:
        try:
            tables = camelot.read_pdf(str(pdf_path), pages="all", flavor=flavor)
        except Exception:
            continue
        for i, t in enumerate(tables, start=1):
            df = t.df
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

def main(pdf_path: Path = None):
    ensure_dirs()
    if pdf_path is None:
        pdf_path = default_pdf_path()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    items = []
    # Preferred path
    try:
        items += extract_with_pdfplumber(pdf_path)
    except Exception as e:
        print("[warn] pdfplumber failed:", e)
    # Optional fallback
    items += extract_with_camelot(pdf_path)

    out_index = INTERIM_DIR / "tables" / "index.jsonl"
    write_jsonl(out_index, items)
    print(f"[ok] tables extracted: {len(items)}")
    print(" index ->", out_index)

if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(pdf)
