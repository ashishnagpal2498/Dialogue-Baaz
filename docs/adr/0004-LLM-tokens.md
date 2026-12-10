# ADR-0004: LLM Token Usage - Enrich Data

- Status: proposed | accepted | superseded by ADR-XXXX
- Date: 2026-12-06

## Context
We are calculating the cost and token usage to enrich the data for further processing
Currently we have dataset which are merely just dialogues from the movies.  
By enriching the data - we mean converting its meaning to english equivalent with tone and emotions.

Groq's free-plan limits for gpt-oss-20b (from Groq's rate-limits docs): 
- 30 requests/min, 
- 1,000 requests/day, 
- 8,000 tokens/min, 
- 200,000 tokens/day. 

Groq's default reasoning_effort is medium for openai/gpt-oss-20b 

## Options considered
| Option | Pros | Cons | Measured result |
|---|---|---|---|



Option	Trade-off
A. Enrich a random subset (about 1,500–2,000 rows) over several days	Free. Enough to learn and compare embeddings in M2. The corpus is smaller than the final product.
B. Trim the prompt (shorter rules, maybe drop the example)	Cheaper per row. Costs some quality, so test it on 50 rows by hand.
C. Batch several dialogues per call	The 500-token instructions get shared, so cost per row drops a lot. More complex parsing and failure handling.
D. Paid Developer plan	Groq's docs list higher limits there. A few dollars at most for this job, but I haven't checked current prices. Your call.
E. A local model via Ollama	No limits and no cost. Slower, and Hinglish quality is weaker.


If a call costs about N tokens and the limit is 8,000 per minute, then MIN_SECONDS_BETWEEN_CALLS ≈ 60 × N / 8000. At roughly 900 tokens per row that's about 7 seconds. Start there and adjust from your measured tokens per row.

## Decision
For gpt-oss models, Groq's docs say reasoning_effort accepts low, medium or high, and low means a small number of reasoning tokens. That's the real lever. Excluding reasoning from the response doesn't make the model stop thinking.


## Evidence
Link to the experiment, notebook or eval report. "I felt it was better" is not evidence.

## Consequences
What gets easier, what gets harder, what would make us revisit this.


Rough estimate of token usage 
- Prompt - ~2,000 characters, about 510 tokens. 
- Dialogues - ~200 token 
- ~700 Input Tokens
- Ouput - JSON format - 

Error finding due to LLM tokens

Error type  | 	What it means	| What to do  
|------------| ----------------- | -----------
RateLimitError (429)	| You hit a limit, not a model problem	| Throttle, cut tokens per call
BadReply, cut off | 	Reasoning ate the completion budget	| Lower REASONING_EFFORT, or raise MAX_COMPLETION_TOKENS
BadReply, empty	| The model returned only reasoning | 	Same fix; read the raw reply
ValidationError, reply not JSON	Model | ignored the format (prose, refusal) | 	Prompt or JSON-mode issue
ValidationError, reply is valid JSON |	A field broke a rule (too short, missing key) |	Read which field, then fix the prompt or loosen the schema
ConnectionError or timeout |	Network |	The retries should handle it
