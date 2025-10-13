import json, re, sys, os, hashlib
from pathlib import Path
from typing import Iterable, Dict, Any, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"
OUTPUT_DIR = ROOT / "outputs"

def ensure_dirs():
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    (INTERIM_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (INTERIM_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "kg-jsonl").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "reports").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "cypher").mkdir(parents=True, exist_ok=True)

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_yaml(path: Path):
    try:
        import yaml
    except Exception as e:
        raise RuntimeError("PyYAML is required for reading YAML files. Install with `pip install pyyaml`.") from e
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

def short(text: str, n: int = 200):
    t = (text or "").strip().replace("\n", " ")
    return t if len(t) <= n else t[:n-1] + "…"

def find_iter(pattern: str, text: str):
    return list(re.finditer(pattern, text, flags=re.MULTILINE))

def config_paths():
    return {
        "schema": CONFIG_DIR / "schema.json",
        "patterns": CONFIG_DIR / "patterns.yml",
        "ontology": CONFIG_DIR / "ontology.yml",
    }

def default_pdf_path():
    p = DATA_DIR / "input" / "IDF.pdf"
    if not p.exists():
        p = ROOT / "IDF.pdf"
    return p

# ---------- v2 helpers ----------
def slug(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip()).lower()
    s = re.sub(r"[^a-z0-9%/()+\- ]+", "", s)
    return re.sub(r"[ /]+", "_", s)

def stable_id(*parts: str, prefix: str = "") -> str:
    s = "::".join([p or "" for p in parts])
    h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}{h}"

def mmolL_to_mgdl(val: float) -> float:
    # glucose conversion factor ~18.0
    return round(val * 18.0, 1)

def mgdl_to_mmolL(val: float) -> float:
    return round(val / 18.0, 2)

def nearest_by_y(bboxes: List[Tuple[float,float,float,float]], ref: Tuple[float,float,float,float]):
    # pick bbox with min vertical distance from ref
    ry0, ry1 = ref[1], ref[3]
    def dist(b):
        y0, y1 = b[1], b[3]
        return min(abs(y0-ry1), abs(y1-ry0), abs((y0+y1)/2 - (ry0+ry1)/2))
    return min(bboxes, key=dist) if bboxes else None
