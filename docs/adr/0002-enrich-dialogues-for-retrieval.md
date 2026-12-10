# ADR-0002: Enrich dialogues with LLM-generated situation text

- Status: proposed (validated or rejected by the M2 embedding experiments)

## Context
Users describe situations in plain English. Dialogues are short, often romanized Hinglish lines.
The vocabulary overlap between query and document is tiny, so embedding only the raw line is
expected to retrieve badly.

## Options
1. Embed the raw dialogue only (baseline).
2. Embed an LLM-written English `situation` + `meaning_en` (this ADR's proposal).
3. Embed raw dialogue + situation together.
4. No enrichment, rely on query rewriting / HyDE at query time.

## Decision (for M1)
Generate `meaning_en`, `situation`, `emotion`, `tone`, `tags` per dialogue with a hosted LLM,
using controlled vocabularies for emotion/tone, and keep the raw dialogue too so options 1-3 can be compared.

## Risks
- The LLM may invent scene context it does not know. Mitigation: prompt says describe only what the line implies;
  hand-review 50 random rows (`python -m pipeline.report --review 50`) and record the accuracy here.
- Index text and eval queries written by the same model would flatter the result. Mitigation: golden-set drafting
  uses a different model and sees only the raw dialogue.

## Evidence
TODO after M2: recall@k / MRR for options 1-4.


What accuracy threshold will you set before you start rating (I put 85% as a placeholder), and what would you change first if situation_ok came in below it?