"""Central config: paths and env vars. Import from here, never hardcode paths."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
GOLDEN = DATA / "golden"

CLEAN_CSV = INTERIM / "dialogues_clean.csv"
ENRICHED_JSONL = PROCESSED / "dialogues_enriched.jsonl"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ENRICH_MODEL = os.getenv("ENRICH_MODEL", "llama-3.3-70b-versatile")
GOLDEN_MODEL = os.getenv("GOLDEN_MODEL", "llama-3.1-8b-instant")
SCRAPE_DELAY = float(os.getenv("SCRAPE_DELAY_SECONDS", "1.0"))
