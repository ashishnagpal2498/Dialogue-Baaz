# JSON Vs JSONL

## Definition
JSON is a single structured document (usually an object or array), while JSONL (JSON Lines) stores one standalone JSON value per line separated by newlines.  
- Structure: JSON wraps data in a single root object {} or array []. JSONL has no **outer brackets or commas** between records — each line is its own valid JSON value (commonly an object).
- Appending data: Adding a record to a JSON array usually requires parsing and rewriting the file. Adding a record to JSONL is just appending a new line.


## Example
