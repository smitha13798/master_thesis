"""
Extract embedded images/figures from the PDF and create an enriched index.

Outputs:
  data/interim/figures/page{p}_img{i}.png/jpg
  data/interim/figures/index.jsonl        # ENRICHED: + caption_number, caption_text, type
  data/interim/flow_edges.jsonl           # NEW: directed edges for flowcharts (if applicable)
"""
import io, sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from PIL import Image
import fitz  # PyMuPDF

from _helpers import (
    ensure_dirs, INTERIM_DIR, default_pdf_path,
    write_jsonl, read_jsonl, nearest_by_y
)

# ---------------- basics ----------------

def _edge_density(pil_img: Image.Image, thresh: float = 20.0) -> float:
    g = np.asarray(pil_img.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    return float((mag > thresh).mean())

def extract_images_from_pdf(
    pdf_path: Path,
    output_folder: Path,
    skip_backgrounds: bool = True,
    page_cover_thresh: float = 0.60,
    edge_density_thresh: float = 0.01,
    min_area_px: int = 10_000,
) -> List[Dict[str, Any]]:
    """
    Save images and return a minimal row per image for indexing.
    """
    output_folder.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    rows: List[Dict[str, Any]] = []

    for pno, page in enumerate(doc, start=1):
        imgs = page.get_images(full=True)
        page_area = page.rect.width * page.rect.height
        for idx, info in enumerate(imgs, start=1):
            xref, w, h = info[0], info[2], info[3]
            if w * h < min_area_px:
                continue
            rects = page.get_image_rects(xref)  # may be multiple draws
            cover = 0.0
            if rects:
                cover = max((r.width * r.height) / page_area for r in rects)
            base = doc.extract_image(xref)
            img_bytes = base["image"]; ext = base["ext"]
            pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # skip likely backgrounds if desired
            if skip_backgrounds and cover >= page_cover_thresh:
                if _edge_density(pil) < edge_density_thresh:
                    continue

            out = output_folder / f"page{pno}_img{idx}.{ext}"
            pil.save(out)
            bbox = [float(rects[0].x0), float(rects[0].y0), float(rects[0].x1), float(rects[0].y1)] if rects else None

            rows.append({
                "page_id": pno,
                "img_id": f"page{pno}_img{idx}",
                "xref": xref,
                "path": str(out.relative_to(INTERIM_DIR)),
                "width": w,
                "height": h,
                "cover_ratio": round(cover, 3),
                "bbox": bbox,
            })
    return rows

# ---------------- captions + typing ----------------

def _load_captions() -> Dict[int, List[Dict[str, Any]]]:
    """
    Load captions.jsonl produced by 00_parse_pdf.py.
    Expected fields: page_id, type ('table'|'figure'), number, text, bbox (optional)
    """
    path = INTERIM_DIR / "captions.jsonl"
    caps = [r for r in read_jsonl(path)] if path.exists() else []
    by_page: Dict[int, List[Dict[str, Any]]] = {}
    for c in caps:
        by_page.setdefault(c.get("page_id"), []).append(c)
    return by_page

def attach_caption_fields(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    For each figure row, attach nearest caption on the same page, storing number and text.
    """
    caps_by_page = _load_captions()
    for r in rows:
        cands = caps_by_page.get(r["page_id"], [])
        if not cands:
            continue
        cap: Optional[Dict[str, Any]] = None
        if r.get("bbox") and any(c.get("bbox") for c in cands):
            target = nearest_by_y(
                [tuple(c["bbox"]) for c in cands if c.get("bbox")],
                tuple(r["bbox"])
            ) if r.get("bbox") else None
            cap = next((c for c in cands if c.get("bbox") and tuple(c["bbox"]) == target), None)
        cap = cap or cands[0]
        # store fields (align with 00_parse_pdf.py output)
        r["caption_number"] = cap.get("number")
        r["caption_text"] = cap.get("text")
        r["caption_type"] = cap.get("type")
    return rows

def _tag_type(caption_text: Optional[str], page_id: int) -> str:
    t = (caption_text or "").lower()
    if any(k in t for k in ["risk factor-based screening", "blood testing", "re-assess periodically"]) or page_id == 28:
        return "screening_flow"
    if any(k in t for k in ["basal insulin", "prandial", "premixed", "mdi", "insulin pump"]) or page_id == 69:
        return "insulin_intensification_flow"
    if any(k in t for k in ["complications", "retinopathy", "neuropathy", "masld", "ckd", "cardio-renal"]) or page_id == 89:
        return "complications_overview"
    if any(k in t for k in ["reduced premature mortality", "quality of life", "glycaemic control"]) or page_id == 90:
        return "care_pillars"
    if any(k in t for k in ["kdigo", "gfr", "albuminuria"]) or page_id == 92:
        return "kdigo_heatmap"
    return "figure"

def tag_types(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for r in rows:
        r["type"] = _tag_type(r.get("caption_text"), r.get("page_id"))
    return rows

# ---------------- flow edges ----------------

def _build_flow_edges(fig_type: str, page_id: int) -> List[Dict[str, Any]]:
    """
    Seed directed edges for the two algorithm flowcharts.
    """
    edges: List[Dict[str, Any]] = []
    if fig_type == "screening_flow":
        edges += [
            {"page_id": page_id, "fig_type": fig_type, "from": "Risk factor-based screening", "to": "High risk"},
            {"page_id": page_id, "fig_type": fig_type, "from": "High risk", "to": "Blood testing (FPG/OGTT/HbA1c)"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Blood testing (FPG/OGTT/HbA1c)", "to": "Diabetes"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Blood testing (FPG/OGTT/HbA1c)", "to": "Intermediate hyperglycaemia"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Blood testing (FPG/OGTT/HbA1c)", "to": "Normal"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Diabetes", "to": "Diabetes treatment"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Intermediate hyperglycaemia", "to": "Diabetes prevention programme"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Normal", "to": "Re-assess periodically"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Any branch", "to": "Regular monitoring"},
        ]
    elif fig_type == "insulin_intensification_flow":
        edges += [
            {"page_id": page_id, "fig_type": fig_type, "from": "Basal insulin ± other oral agents", "to": "Add prandial insulin"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Basal insulin ± other oral agents", "to": "Switch to premixed insulin"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Basal insulin ± other oral agents", "to": "Add GLP-1RA"},
            {"page_id": page_id, "fig_type": fig_type, "from": "Any path (if target not met)", "to": "Multiple daily insulin (MDI) / Basal–bolus"},
            {"page_id": page_id, "fig_type": fig_type, "from": "MDI / Basal–bolus (if target not met)", "to": "Insulin pump"},
        ]
    return edges

def build_flow_edges(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    for r in rows:
        edges += _build_flow_edges(r.get("type"), r.get("page_id"))
    return edges

# ---------------- main ----------------

def main(pdf_path: Optional[Path] = None):
    ensure_dirs()
    pdf_path = pdf_path or default_pdf_path()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    out_dir = INTERIM_DIR / "figures"

    # 1) extract and save images
    rows = extract_images_from_pdf(pdf_path, out_dir)

    # 2) enrich index with caption fields + typed labels
    rows = attach_caption_fields(rows)
    rows = tag_types(rows)

    # 3) write enriched index (backward compatible: same filename, more fields)
    write_jsonl(out_dir / "index.jsonl", rows)

    # 4) optional: seed flow edges for the two algorithms
    edges = build_flow_edges(rows)
    if edges:
        write_jsonl(INTERIM_DIR / "flow_edges.jsonl", edges)

    print(f"[ok] Saved {len(rows)} images to '{out_dir}'")
    print(f" index -> {out_dir / 'index.jsonl'}")
    if edges:
        print(f" flow edges -> {INTERIM_DIR / 'flow_edges.jsonl'}")

if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else default_pdf_path()
    main(p)
