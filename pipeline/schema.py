"""Data contracts. Everything downstream (embedding, retrieval, eval) relies on these."""
import re

from pydantic import BaseModel, Field, field_validator

# Controlled vocabularies: they make filtering and evaluation possible later.
# Free-text emotions ("kinda sad but hopeful") are impossible to filter on.
# Claude Closed lists make emotion and tone filterable and measurable in Module 3. 
# Claude Keep them small (~10–25 values), because too many near-synonyms make the model pick inconsistently
EMOTIONS = [
    "anger", "sadness", "joy", "love", "heartbreak", "betrayal", "motivation",
    "courage", "friendship", "humor", "sarcasm", "pride", "regret", "fear",
    "defiance", "nostalgia", "loneliness", "hope", "revenge", "confidence",
    "gratitude", "other",
]
TONES = [
    "funny", "serious", "dramatic", "sarcastic", "inspirational", "romantic",
    "menacing", "philosophical", "casual", "emotional",
]


class Enrichment(BaseModel):
    """The extra text an LLM writes for one dialogue, so it can be found by SITUATION."""

    meaning_en: str = Field(min_length=3, max_length=400)    # the line in plain English
    situation: str = Field(min_length=10, max_length=500)    # when a real person would use it
    emotion: list[str] = Field(min_length=1, max_length=3)
    tone: list[str] = Field(min_length=1, max_length=2)
    tags: list[str] = Field(default_factory=list, max_length=8)

    # mode="before" means these run BEFORE the length limits above. So a model that returns four
    # emotions gets trimmed to three instead of failing validation and wasting a paid API call.
    # Rule of thumb: be liberal in what you accept, strict in what you store.
    @field_validator("emotion", mode="before")
    @classmethod
    def _clean_emotion(cls, value):
        items = [str(v).strip().lower() for v in _as_list(value) if str(v).strip()]
        return [v if v in EMOTIONS else "other" for v in items][:3] or ["other"]

    @field_validator("tone", mode="before")
    @classmethod
    def _clean_tone(cls, value):
        items = [str(v).strip().lower() for v in _as_list(value) if str(v).strip()]
        return [v if v in TONES else "casual" for v in items][:2] or ["casual"]

    @field_validator("tags", mode="before")
    @classmethod
    def _clean_tags(cls, value):
        items = value if isinstance(value, list) else []
        return [str(v).strip().lower() for v in items if str(v).strip()][:8]

    @classmethod
    def from_llm_json(cls, raw: str) -> "Enrichment":
        """Parse AND validate the model's reply in one step.

        Raises pydantic.ValidationError for invalid JSON as well as for wrong content, so the
        caller only needs to handle one exception type.
        """
        text = raw.strip()
        # Some models wrap JSON in ```json fences even when told not to.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
        return cls.model_validate_json(text)

def _as_list(value) -> list:
    """LLMs sometimes return "joy" instead of ["joy"]. Accept both."""
    return value if isinstance(value, list) else [value]
    

class Dialogue(BaseModel):
    """One cleaned dialogue (the output of pipeline.clean)."""

    id: str
    movie: str
    year: int | None = None
    dialogue: str
    source_id: str | None = None


class EnrichedDialogue(Dialogue, Enrichment):
    """A dialogue plus its enrichment, and the receipts for how it was made."""

    enrich_model: str       # which LLM wrote the enrichment
    prompt_version: str