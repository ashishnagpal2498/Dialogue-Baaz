# ADR-0003: Copyright and data use for scraped dialogues

- Status: OPEN, must be decided before any public deployment

## Context
Film dialogues are copyrighted. Scraping and compiling them for personal learning is one thing;
serving them to other users from a deployed app is another. Site terms of use also apply to scraping.

## To decide
- Respect robots.txt and the site's terms (the scraper checks robots.txt and rate-limits itself).
- Show only short lines, always attribute movie (and year), never offer bulk download.
- Keep the deployed app non-commercial and private/invite-only unless the licensing question is resolved.
- Do not redistribute the raw dataset in the repo (data/ is gitignored).
