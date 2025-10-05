"""
Build sections and chunks from parsed blocks.
Heuristics: chapter/section headings & "RECOMMENDATIONS" markers using patterns.yml.
Outputs:
  data/interim/sections.jsonl
  data/interim/chunks.jsonl
"""
from pathlib import Path
import re, json
from _helpers import INTERIM_DIR, CONFIG_DIR, ensure_dirs, load_yaml, write_jsonl, read_jsonl, short

def main():
    ensure_dirs()
    patterns = load_yaml(CONFIG_DIR / "patterns.yml")
    chapter_re = re.compile(patterns["headings"]["chapter"], re.I)
    section_re = re.compile(patterns["headings"]["section"], re.I)
    rec_re = re.compile(patterns["headings"]["recommendation_block"], re.I)

    blocks = list(read_jsonl(INTERIM_DIR / "blocks.jsonl"))
    # Sort by page, then y coordinate if available
    def sort_key(b):
        bbox = b.get("bbox") or [0,0,0,0]
        y = bbox[1] if isinstance(bbox, (list,tuple)) and len(bbox)>=2 else 0
        return (b["page_id"], y)
    blocks.sort(key=sort_key)

    sections = []
    chunks = []
    current = {"section_id": None, "title": None, "page_start": None, "page_end": None, "chunks": []}
    buf = []
    sid_counter = 0
    chunk_counter = 0

    def flush_chunk():
        nonlocal buf, chunk_counter
        if not buf:
            return None
        text = "\n".join(buf).strip()
        if not text:
            buf = []
            return None
        chunk_counter += 1
        ch = {
            "chunk_id": f"ch{chunk_counter:04d}",
            "text": text,
            "source": {"page": cur_page}
        }
        chunks.append(ch)
        if current["section_id"]:
            current["chunks"].append(ch["chunk_id"])
        buf = []
        return ch

    def flush_section():
        nonlocal current
        if current["section_id"]:
            sections.append(current)
        current = {"section_id": None, "title": None, "page_start": None, "page_end": None, "chunks": []}

    cur_page = 1
    for b in blocks:
        cur_page = b["page_id"]
        txt = b.get("text","").strip()
        if not txt:
            continue

        # New section?
        if chapter_re.search(txt) or section_re.search(txt):
            flush_chunk()
            flush_section()
            sid_counter += 1
            title_line = txt.splitlines()[0][:120]
            current = {
                "section_id": f"sec{sid_counter:03d}",
                "title": title_line,
                "page_start": cur_page,
                "page_end": cur_page,
                "chunks": []
            }
            continue

        # Recommendation block marker creates a smaller chunk boundary
        if rec_re.search(txt):
            flush_chunk()
            buf.append(txt)
            flush_chunk()
            continue

        # Accumulate regular text
        buf.append(txt)
        current["page_end"] = cur_page if current.get("page_start") else cur_page

        # Cut chunk when it grows too big
        if sum(len(x) for x in buf) > 1500:
            flush_chunk()

    # Finish
    flush_chunk()
    flush_section()

    write_jsonl(INTERIM_DIR / "sections.jsonl", sections)
    write_jsonl(INTERIM_DIR / "chunks.jsonl", chunks)
    print(f"[ok] sections: {len(sections)}, chunks: {len(chunks)}")
    if sections:
        print(" first section:", sections[0]["title"])

if __name__ == "__main__":
    main()
