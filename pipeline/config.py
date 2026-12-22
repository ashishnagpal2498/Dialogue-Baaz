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
SCRAPE_DELAY = float(os.getenv("SCRAPE_DELAY_SECONDS", "1.0"))

# Only reasoning models (gpt-oss, qwen3...) accept this. Leave empty for other models: sending it
# to a model that does not support it makes the API answer 400.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "")            # "low" | "medium" | "high" | ""
MAX_COMPLETION_TOKENS = int(os.getenv("MAX_COMPLETION_TOKENS", "1500"))
# Spacing between calls across ALL threads. 0 = no throttle.
MIN_SECONDS_BETWEEN_CALLS = float(os.getenv("MIN_SECONDS_BETWEEN_CALLS", "2"))

# Model that drafts the golden-set questions. Use a DIFFERENT model than ENRICH_MODEL, so the test
# is not written by the same model that wrote the search text. Pick an id from your own Groq model list.
GOLDEN_MODEL = os.getenv("GOLDEN_MODEL", "openai/gpt-oss-20b")