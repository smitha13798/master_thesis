"""
02_extract_images_figures.py
Extracts embedded images and figure crops based on caption boxes.
Outputs:
  data/interim/figures/img_{page}_{i}.png         (embedded images)
  data/interim/figures/figcrop_{page}_{i}.png     (area above a detected Figure caption)
  data/interim/figures/index.jsonl                (metadata)
Notes:
  - Requires PyMuPDF for image extraction and cropping.
  - Uses captions from data/interim/captions.jsonl created by 00_parse_pdf.py.
  - Cropping heuristic: take a rectangle above the caption's bbox (same width), up to a max height.
"""
from pathlib import Path
import io, sys
from typing import List, Dict, Any
from _helpers import INTERIM_DIR, ensure_dirs, default_pdf_path, read_jsonl, write_jsonl, short

def extract_embedded_images(pdf_path: Path):
    import fitz  # PyMuPDF
    doc = fitz.open(pdf_path)
    items = []
    out_dir = INTERIM_DIR / "Figure"
    out_dir.mkdir(parents=True, exist_ok=True)

    for pno in range(len(doc)):
        page = doc[pno]
        images = page.get_images(full=True)  # [(xref, smth...)]
        for idx, img in enumerate(images, start=1):
            xref = img[0]
            try:
                pix = fitz.Pixmap(doc, xref)
                # If CMYK or alpha formats, convert
                if pix.n >= 5:  # CMYK
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                if pix.alpha:   # remove alpha
                    pix = fitz.Pixmap(pix, 0)
                out_path = out_dir / f"img_{pno+1}_{idx}.png"
                pix.save(out_path)
                items.append({
                    "image_id": f"img_{pno+1}_{idx}",
                    "page_id": pno+1,
                    "type": "embedded",
                    "file_path": str(out_path.relative_to(INTERIM_DIR)),
                    "bbox": None
                })
            except Exception:
                continue
    return items

def crop_figures_from_captions(pdf_path: Path):
    import fitz  # PyMuPDF
    captions_path = INTERIM_DIR / "captions.jsonl"
    if not captions_path.exists():
        return []
    captions = list(read_jsonl(captions_path))
    if not captions:
        return []
    doc = fitz.open(pdf_path)
    out = []
    out_dir = INTERIM_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Heuristic: for each caption bbox, crop a rectangle directly above it on the same page
    # height: min(40% of page height, 1.5x caption height), respecting top margin
    for cap_idx, cap in enumerate(captions, start=1):
        page_id = cap.get("page_id")
        bbox = cap.get("bbox")
        caption_text = cap.get("caption")
        if not bbox or not page_id:
            continue
        page = doc[page_id-1]
        page_rect = page.rect
        cap_rect = fitz.Rect(*bbox)
        cap_h = cap_rect.height
        max_h = min(page_rect.height * 0.4, cap_h * 1.5)
        # define crop region: above caption, same left-right, same width; ensure within page
        top = max(page_rect.y0, cap_rect.y0 - max_h)
        left = cap_rect.x0
        right = cap_rect.x1
        rect = fitz.Rect(left, top, right, cap_rect.y0)
        if rect.height <= 5:  # skip tiny
            continue
        try:
            pix = page.get_pixmap(clip=rect, dpi=200)
            out_path = out_dir / f"figcrop_{page_id}_{cap_idx}.png"
            pix.save(out_path)
            out.append({
                "image_id": f"figcrop_{page_id}_{cap_idx}",
                "page_id": page_id,
                "type": "figure_crop",
                "file_path": str(out_path.relative_to(INTERIM_DIR)),
                "bbox": [rect.x0, rect.y0, rect.x1, rect.y1],
                "caption": caption_text
            })
        except Exception:
            continue
    return out

def main(pdf_path: Path = None):
    ensure_dirs()
    if pdf_path is None:
        pdf_path = default_pdf_path()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    items = []
    try:
        items += extract_embedded_images(pdf_path)
    except Exception as e:
        print("[warn] embedded image extraction failed:", e)

    try:
        items += crop_figures_from_captions(pdf_path)
    except Exception as e:
        print("[warn] figure cropping failed:", e)

    out_index = INTERIM_DIR / "figures" / "index.jsonl"
    write_jsonl(out_index, items)
    print(f"[ok] images/figures extracted: {len(items)}")
    print(" index ->", out_index)

if __name__ == "__main__":
    from pathlib import Path
    import sys
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(pdf)
