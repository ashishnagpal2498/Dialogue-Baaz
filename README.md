# Dialogue Agent: Bollywood dialogue RAG agent

Describe a situation, get the best-fitting famous Bollywood dialogue. The point of the project is to
understand the engineering decisions: embeddings, LLM choice, guardrails, evals, security, deployment.

## Roadmap
| Module | What | Status |
|---|---|---|
| M0 | Repo, config, ADRs, compose skeleton | done |
| M1 | Data: scrape, clean, enrich, golden set | in progress |
| M2 | RAG pipeline: embeddings, vector store, hybrid, rerank, retrieval evals | next |
| M3 | Agent: LLM bake-off, guardrails, end-to-end evals, tracing | |
| M4 | Backend (FastAPI), password+JWT auth, security | |
| M5 | Frontend (Angular) | |
| M6 | Deployment and performance | |
| M7 | OAuth 2.0 and hardening | |

## Quickstart (macOS)
```bash
make install && source venv/bin/activate
cp .env.example .env          # add GROQ_API_KEY
make test
```

## M1 workflow
```bash
# 1. scrape (smoke test first, then drop the limits)
make scrape ARGS="--letters A --limit-movies 3"
make scrape

# 2. clean + dedupe (optionally merge a second dataset)
make clean
make clean ARGS="--extra-csv path/to/other.csv --movie-col Movie --dialogue-col Dialogue --extra-source kaggle"

# 3. enrich with Groq (try 20 first, it is resumable)
make enrich ARGS="--limit 20"
make enrich
make report ARGS="--review 50"     # read the 50 rows yourself, record accuracy in ADR-0002

# 4. golden set
make golden-draft ARGS="--n 150"
# edit data/golden/candidates.csv: approved=1 for good rows, other fitting ids in also_ok_ids (pipe separated)
make golden-final
```

## Layout
`pipeline/` data pipeline, `agent/` `backend/` `frontend/` `deploy/` `eval/` (later modules), `docs/adr/` decisions, `data/` (gitignored except golden set).
