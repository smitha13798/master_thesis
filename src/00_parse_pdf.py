"""
Parse PDF into layout-aware JSONL files.
Outputs:
  data/interim/pages.jsonl
  data/interim/blocks.jsonl
  data/interim/captions.jsonl
  data/interim/raw_text.txt
"""
from pathlib import Path
import re, sys
from _helpers import ensure_dirs, INTERIM_DIR, default_pdf_path, short

def save(path: Path, rows):
    from _helpers import write_jsonl
    write_jsonl(path, rows)

def parse_with_pymupdf(pdf_path: Path):
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    pages = []
    blocks = []
    captions = []
    raw_lines = []

    caption_re = re.compile(r"^(Table|Figure)\s+\d+[:.)]?\s*", flags=re.I)

    for pno in range(len(doc)):
        page = doc[pno]
        width, height = page.rect.width, page.rect.height
        pages.append({"page_id": pno+1, "width": width, "height": height})

        # Extract blocks with coordinates & font info
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            if "lines" not in b: 
                continue
            bbox = [float(x) for x in b.get("bbox", [])]
            text = ""
            max_size = 0.0
            bold = False
            for line in b["lines"]:
                for span in line.get("spans", []):
                    text += span.get("text","")
                    max_size = max(max_size, float(span.get("size", 0)))
                    if "bold" in (span.get("font","").lower()):
                        bold = True
                text += "\n"
            t = text.strip()
            if not t:
                continue
            blocks.append({
                "page_id": pno+1,
                "bbox": bbox,
                "text": t,
                "font_size": max_size,
                "bold": bold
            })
            raw_lines.append(t)

            # Simple caption detection
            first_line = t.splitlines()[0] if t else ""
            if caption_re.match(first_line):
                captions.append({
                    "page_id": pno+1,
                    "bbox": bbox,
                    "caption": first_line
                })

    return pages, blocks, captions, "\n".join(raw_lines)

def parse_with_pypdf(pdf_path: Path):
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    pages = []
    blocks = []
    captions = []
    raw_lines = []
    caption_re = re.compile(r"^(Table|Figure)\s+\d+[:.)]?\s*", flags=re.I)

    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_id": idx+1, "width": None, "height": None})
        blocks.append({"page_id": idx+1, "bbox": None, "text": text, "font_size": None, "bold": None})
        raw_lines.append(text)
        # caption detection (text-only)
        for line in text.splitlines():
            if caption_re.match(line.strip()):
                captions.append({"page_id": idx+1, "bbox": None, "caption": line.strip()})
    return pages, blocks, captions, "\n".join(raw_lines)

def main(pdf_path: Path):
    ensure_dirs()
    try:
        import fitz  # noqa: F401
        pages, blocks, captions, raw_text = parse_with_pymupdf(pdf_path)
        engine = "pymupdf"
    except Exception as e:
        print("[warn] PyMuPDF unavailable or failed:", e)
        print("[info] Falling back to PyPDF (text only).")
        from pypdf import PdfReader  # verify availability
        pages, blocks, captions, raw_text = parse_with_pypdf(pdf_path)
        engine = "pypdf"

    save(INTERIM_DIR / "pages.jsonl", pages)
    save(INTERIM_DIR / "blocks.jsonl", blocks)
    save(INTERIM_DIR / "captions.jsonl", captions)
    (INTERIM_DIR / "raw_text.txt").write_text(raw_text, encoding="utf-8")

    print(f"[ok] Parsed with {engine}.")
    print(f" pages: {len(pages)}, blocks: {len(blocks)}, captions: {len(captions)}")
    print(" raw text ->", INTERIM_DIR / "raw_text.txt")

if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else default_pdf_path()
    if not pdf.exists():
        raise SystemExit(f"PDF not found: {pdf}")
    main(pdf)
