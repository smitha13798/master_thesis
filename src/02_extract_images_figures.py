import fitz 
import os
import io
import numpy as np
from PIL import Image

def _edge_density(pil_img: Image.Image, thresh: float = 20.0) -> float:
    """Fraction of pixels with strong intensity change (simple Sobel-style)."""
    g = np.asarray(pil_img.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    return (mag > thresh).mean()

def extract_images_from_pdf(
    pdf_path,
    output_folder="data/interim/figures",
    skip_backgrounds=True,
    page_cover_thresh=0.60,   # if an image covers >60% of the page
    edge_density_thresh=0.01, # and <1% pixels are edges, treat as background
    min_area_px=10_000,       # skip tiny images/icons
):
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)
    saved = 0

    for pno, page in enumerate(doc, start=1):
        imgs = page.get_images(full=True)
        for idx, info in enumerate(imgs, start=1):
            xref = info[0]
            w, h = info[2], info[3]
            if w * h < min_area_px:
                continue

            # Where on the page is this image drawn?
            rects = page.get_image_rects(xref)  # list of fitz.Rect
            page_area = page.rect.width * page.rect.height
            cover = 0.0
            if rects:
                cover = max((r.width * r.height) / page_area for r in rects)

            # Load the actual bitmap
            base = doc.extract_image(xref)
            img_bytes = base["image"]
            ext = base["ext"]
            pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            # Heuristic: very smooth + covers most of page => likely background
            if skip_backgrounds and cover >= page_cover_thresh:
                if _edge_density(pil) < edge_density_thresh:
                    # print(f"Skip page {pno} img {idx}: background-like")
                    continue

            out = os.path.join(output_folder, f"page{pno}_img{idx}.{ext}")
            pil.save(out)
            saved += 1

    print(f"✅ Saved {saved} images to '{output_folder}'")


extract_images_from_pdf('C:/Users/sushm/OneDrive/Desktop/Thesis/kg-idf-starter/data/input/IDF.pdf')
