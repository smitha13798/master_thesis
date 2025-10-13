"""
Parse PDF into layout-aware JSONL + sectioned chunks + heading/caption hints.

Outputs (interim):
  pages.jsonl
  blocks.jsonl
  captions.jsonl          # multi-line, typed (table/figure), number captured
  headings.jsonl          # NEW: detected headings with level estimates
  sections.jsonl          # NEW: hierarchical sections per page span
  chunks.jsonl            # NEW: text chunks with section ids
  raw_text.txt
  meta.json               # NEW: run metadata (engine, counts, sha256)
"""
from pathlib import Path
import re
import sys
import json
import hashlib
import unicodedata as ud
from statistics import mean, pstdev
from typing import List, Dict, Any, Tuple, Optional

from _helpers import (
    ensure_dirs, INTERIM_DIR, default_pdf_path, short,
    write_jsonl, stable_id
)

# ---- Heuristics & regexes ----
CAPTION_HEAD_RE = re.compile(r"^(Table|Figure)\s+(\d+(?:\.\d+)*)[:.)]?\s*(.*)$", re.I)
HEADING_TEXT_RE = re.compile(r"^(chapter\s+\d+|recommendations?|key\s+points?|glossary|abbreviations|references)\b", re.I)
ALL_CAPTION_RE = re.compile(r"^(Table|Figure)\s+\d+", re.I)

# Uppercase-ish headline detector: long all-caps line, allowing space/digits/punct
SCREAM_CASE_RE = re.compile(r"^[A-Z0-9 \-—–:()]{6,}$")

def _save(path: Path, rows): write_jsonl(path, rows)

def _normalize_text(t: str) -> str:
    """Unicode normalize; fix hyphenation across line breaks; collapse whitespace."""
    if not t:
        return ""
    # NFC/NFKC normalization
    t = ud.normalize("NFKC", t)
    # Remove soft hyphen
    t = t.replace("\u00AD", "")
    # Repair hyphenated line breaks: foo-\nbar -> foobar
    t = re.sub(r"-\s*\n\s*", "", t)
    # Collapse newlines to spaces (keep paragraphs roughly)
    t = re.sub(r"[ \t]*\n[ \t]*", " ", t)
    # Collapse multiples
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t

# ------------------ PyMuPDF path (preferred) ------------------
def parse_with_pymupdf(pdf_path: Path):
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    pages, blocks, raw_lines = [], [], []

    for pno in range(len(doc)):
        page = doc[pno]
        width, height = page.rect.width, page.rect.height
        pages.append({"page_id": pno + 1, "width": width, "height": height})

        d = page.get_text("dict")
        for b in d.get("blocks", []):
            if "lines" not in b:
                continue
            bbox = [float(x) for x in b.get("bbox", [])]
            text_raw, max_size, bold = "", 0.0, False
            for line in b["lines"]:
                for span in line.get("spans", []):
                    text_raw += span.get("text", "")
                    max_size = max(max_size, float(span.get("size", 0)))
                    if "bold" in (span.get("font", "").lower()):
                        bold = True
                text_raw += "\n"
            t_raw = (text_raw or "").strip()
            if not t_raw:
                continue
            t_joined = _normalize_text(t_raw)
            blocks.append({
                "page_id": pno + 1,
                "bbox": bbox,
                "text": t_raw,
                "text_joined": t_joined,
                "font_size": max_size,
                "bold": bool(bold)
            })
            raw_lines.append(t_raw)

    captions = _detect_captions_pymupdf(blocks)
    return pages, blocks, captions, "\n".join(raw_lines)

def _detect_captions_pymupdf(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Multi-line caption capture by scanning page-ordered blocks and growing forward."""
    captions: List[Dict[str, Any]] = []
    # group by page, sort by top Y (bbox[1])
    pages: Dict[int, List[Dict[str, Any]]] = {}
    for b in blocks:
        pages.setdefault(b["page_id"], []).append(b)
    for pno, blist in pages.items():
        blist = [b for b in blist if b.get("bbox")]
        blist.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
        i = 0
        while i < len(blist):
            b = blist[i]
            first_line = (b["text"].splitlines() or [""])[0].strip()
            m = CAPTION_HEAD_RE.match(first_line)
            if not m:
                i += 1
                continue
            cap_type, cap_no, rest = m.group(1).lower(), m.group(2), m.group(3).strip()
            # grow forward: include immediately following small blocks until next caption/heading/big vertical gap
            lines = [first_line]
            anchor_bottom = b["bbox"][3]
            j = i + 1
            while j < len(blist):
                nb = blist[j]
                nb_first = (nb["text"].splitlines() or [""])[0].strip()
                # stop conditions
                if CAPTION_HEAD_RE.match(nb_first) or HEADING_TEXT_RE.match(nb_first) or SCREAM_CASE_RE.match(nb_first):
                    break
                # big vertical gap
                if nb["bbox"][1] - anchor_bottom > 30:  # ~30px gap heuristic
                    # if still part of caption paragraphs (some styles), allow one paragraph
                    pass
                lines.append(nb_first if nb_first else nb["text"])
                anchor_bottom = max(anchor_bottom, nb["bbox"][3])
                j += 1
            # record caption
            captions.append({
                "page_id": pno,
                "bbox": b["bbox"],
                "type": cap_type,         # "table" | "figure"
                "number": cap_no,         # "1" | "1.1" etc.
                "text": _normalize_text("\n".join(lines))
            })
            i = j
    return captions

# ------------------ PyPDF fallback (text-only) ------------------
def parse_with_pypdf(pdf_path: Path):
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    pages, blocks, raw_lines = [], [], []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_id": idx + 1, "width": None, "height": None})
        blocks.append({
            "page_id": idx + 1,
            "bbox": None,
            "text": text,
            "text_joined": _normalize_text(text),
            "font_size": None,
            "bold": None
        })
        raw_lines.append(text)
    # captions (best-effort): first lines that look like captions
    captions: List[Dict[str, Any]] = []
    for b in blocks:
        for line in (b["text"].splitlines() or []):
            if ALL_CAPTION_RE.match(line.strip()):
                m = CAPTION_HEAD_RE.match(line.strip())
                if m:
                    captions.append({
                        "page_id": b["page_id"],
                        "bbox": None,
                        "type": m.group(1).lower(),
                        "number": m.group(2),
                        "text": line.strip()
                    })
    return pages, blocks, captions, "\n".join(raw_lines)

# ------------------ Headings, sections, chunks ------------------
def _detect_headings(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mark likely headings with a level score using font-size/bold + regex cues."""
    headings: List[Dict[str, Any]] = []
    # compute per-page size thresholds
    by_page: Dict[int, List[float]] = {}
    for b in blocks:
        if b.get("font_size"):
            by_page.setdefault(b["page_id"], []).append(float(b["font_size"]))
    thresholds: Dict[int, float] = {}
    for pno, sizes in by_page.items():
        if not sizes:
            continue
        mu = mean(sizes)
        sigma = pstdev(sizes) if len(sizes) > 1 else 0.0
        thresholds[pno] = mu + sigma * 0.75  # top ~20–25% as heading candidates

    for b in blocks:
        t0 = (b["text"].splitlines() or [""])[0].strip()
        is_large = b.get("font_size") and thresholds.get(b["page_id"], 1e9) and b["font_size"] >= thresholds.get(b["page_id"], 1e9)
        is_bold = bool(b.get("bold"))
        is_headingish = HEADING_TEXT_RE.match(t0) or SCREAM_CASE_RE.match(t0)
        if is_large or is_bold or is_headingish:
            # level estimation
            level = 1 if HEADING_TEXT_RE.match(t0 or "") else (2 if is_large else 3)
            headings.append({
                "page_id": b["page_id"],
                "bbox": b.get("bbox"),
                "text": t0,
                "font_size": b.get("font_size"),
                "bold": b.get("bold"),
                "level": level
            })
    return headings

def _segment_sections(blocks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Simple sectioner based on heading lines (uppercase, 'Chapter N', 'Recommendations')."""
    sections: List[Dict[str, Any]] = []
    chunks: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    buf: List[str] = []

    for b in blocks:
        t = (b.get("text") or "").strip()
        head_line = (t.splitlines() or [""])[0].strip()
        is_heading = bool(HEADING_TEXT_RE.match(head_line) or SCREAM_CASE_RE.match(head_line))
        if is_heading:
            # finalize previous section
            if current:
                if buf:
                    chunks.append({
                        "section_id": current["id"],
                        "page_id": current["page_end"],
                        "text": _normalize_text("\n".join(buf))
                    })
                    buf = []
                sections.append(current)
            # start new
            sid = stable_id(head_line, prefix="sec_")
            current = {
                "id": sid,
                "title": head_line,
                "page_start": b["page_id"],
                "page_end": b["page_id"]
            }
        else:
            if current:
                current["page_end"] = b["page_id"]
                buf.append(t)

    # flush tail
    if current:
        if buf:
            chunks.append({
                "section_id": current["id"],
                "page_id": current["page_end"],
                "text": _normalize_text("\n".join(buf))
            })
        sections.append(current)

    return sections, chunks

# ------------------ Utility ------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# ------------------ Main ------------------
def main(pdf_path: Path):
    ensure_dirs()
    try:
        import fitz  # noqa: F401
        pages, blocks, captions, raw_text = parse_with_pymupdf(pdf_path)
        engine = "pymupdf"
    except Exception as e:
        print("[warn] PyMuPDF unavailable or failed:", e)
        print("[info] Falling back to PyPDF (text only).")
        pages, blocks, captions, raw_text = parse_with_pypdf(pdf_path)
        engine = "pypdf"

    # Headings + Sections/Chunks
    headings = _detect_headings(blocks)
    sections, chunks = _segment_sections(blocks)

    # Persist
    _save(INTERIM_DIR / "pages.jsonl", pages)
    _save(INTERIM_DIR / "blocks.jsonl", blocks)
    _save(INTERIM_DIR / "captions.jsonl", captions)
    _save(INTERIM_DIR / "headings.jsonl", headings)          # NEW
    _save(INTERIM_DIR / "sections.jsonl", sections)          # NEW
    _save(INTERIM_DIR / "chunks.jsonl", chunks)              # NEW
    (INTERIM_DIR / "raw_text.txt").write_text(raw_text, encoding="utf-8")

    meta = {
        "engine": engine,
        "n_pages": len(pages),
        "n_blocks": len(blocks),
        "n_captions": len(captions),
        "n_headings": len(headings),
        "n_sections": len(sections),
        "n_chunks": len(chunks),
        "pdf_sha256": _sha256(pdf_path)
    }
    (INTERIM_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[ok] Parsed with {engine}.")
    print(f" pages: {len(pages)}, blocks: {len(blocks)}, captions: {len(captions)}, headings: {len(headings)}")
    print(f" sections: {len(sections)}, chunks: {len(chunks)}")
    print(" raw text ->", INTERIM_DIR / "raw_text.txt")
    print(" meta ->", INTERIM_DIR / "meta.json")

if __name__ == "__main__":
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else default_pdf_path()
    if not pdf.exists():
        raise SystemExit(f"PDF not found: {pdf}")
    main(pdf)
