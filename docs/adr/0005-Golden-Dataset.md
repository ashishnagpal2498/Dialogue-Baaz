# ADR-NNNN: <decision title>

- Status: proposed
- Date: 2026-12-18

## Context
We are trying to build a golden dataset
Approving rows

approved only when all of these are true:

- A real person could type it.
- This dialogue is a good answer to it.
- It doesn't leak the dialogue's own words or the movie name.


## Approach
- A different model drafts the questions than the one that wrote the search text, and it sees only the raw dialogue, never the enriched text. Otherwise the test is written by the same model that built the index and flatters it. I set the default to openai/gpt-oss-120b. That's a different model but the same family, so it shares some biases. Use another family if you have one, but check it accepts REASONING_EFFORT first.
- Two questions per dialogue: one detailed (2 sentences) and one short and casual (under 12 words), because real users type both ways.
- Split by dialogue, not by question. Both questions from one dialogue go to the same side, otherwise the test set holds a near-copy of something you tuned on. About 30% of dialogues go to test, the rest to dev. Tune on dev only, and keep test locked until your final choices.
- You approve by hand. Only rows with approved = 1 count.
- draft refuses to overwrite candidates.csv, since it will hold your hours of approvals.
## Options considered
| Option | Pros | Cons | Measured result |
|---|---|---|---|

## Decision
What we chose and the one-sentence reason.

## Evidence
Link to the experiment, notebook or eval report. "I felt it was better" is not evidence.

## Consequences
What gets easier, what gets harder, what would make us revisit this.
