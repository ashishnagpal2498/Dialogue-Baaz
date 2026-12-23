"""What text we search, and the list of dialogues to search in."""
from pipeline.load import load_enriched

# What text do we search? This is one of the questions M2 answers.
VARIANTS = ["raw", "situation", "both"]


def text_for(row: dict, variant: str) -> str:
    """The text of one dialogue that we search, for each variant."""
    if variant == "raw":
        return row["dialogue"]                                      # the Hinglish line itself
    if variant == "situation":
        return row["situation"]                                     # the LLM's description of when to use it
    if variant == "both":
        return f"{row['dialogue']} {row['meaning_en']} {row['situation']}"
    raise ValueError(f"unknown variant: {variant}")


def load_corpus(variant: str) -> tuple[list[str], list[str]]:
    """(ids, texts) for every enriched dialogue."""
    rows = load_enriched().to_dict("records")
    ids = [row["id"] for row in rows]
    texts = [text_for(row, variant) for row in rows]
    return ids, texts