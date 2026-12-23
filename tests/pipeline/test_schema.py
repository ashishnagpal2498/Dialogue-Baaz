import pytest
from pydantic import ValidationError

from pipeline.schema import Enrichment

GOOD = {
    "meaning_en": "Do not worry about it",
    "situation": "When a friend is anxious about something outside their control.",
    "emotion": ["hope"],
    "tone": ["casual"],
    "tags": ["reassurance"],
}


def test_valid_enrichment_parses():
    assert Enrichment(**GOOD).emotion == ["hope"]


def test_unknown_values_are_mapped_and_lists_truncated():
    e = Enrichment(**{**GOOD, "emotion": ["Pride", "made-up", "joy", "anger"],
                      "tone": ["Dramatic", "weird", "funny"], "tags": [" Family ", ""]})
    assert e.emotion == ["pride", "other", "joy"]        # lowercased, mapped, cut to 3
    assert e.tone == ["dramatic", "casual"]              # unknown -> casual, cut to 2
    assert e.tags == ["family"]                          # trimmed, blanks removed


def test_single_string_is_accepted_for_list_fields():
    e = Enrichment(**{**GOOD, "emotion": "love", "tone": "romantic"})
    assert e.emotion == ["love"] and e.tone == ["romantic"]


def test_too_short_situation_is_rejected():
    with pytest.raises(ValidationError):
        Enrichment(**{**GOOD, "situation": "short"})


def test_markdown_fenced_json_is_accepted():
    raw = '```json\n{"meaning_en": "Do not worry", "situation": "When a friend is anxious.", "emotion": ["hope"], "tone": ["casual"], "tags": []}\n```'
    assert Enrichment.from_llm_json(raw).emotion == ["hope"]


def test_invalid_json_raises_validation_error():
    with pytest.raises(ValidationError):
        Enrichment.from_llm_json("sorry, I cannot do that")


def test_extra_keys_from_the_model_are_ignored():
    raw = '{"meaning_en": "Do not worry", "situation": "When a friend is anxious.", "emotion": ["hope"], "tone": ["casual"], "tags": [], "confidence": 0.9}'
    assert not hasattr(Enrichment.from_llm_json(raw), "confidence")