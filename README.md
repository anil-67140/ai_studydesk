# StudyDesk AI

A study assistant that answers science questions with sources, makes quizzes and
builds study plans.

## Architecture

    Browser / API / MCP client
        -> FastAPI (API key, rate limit, injection filter, cache)
        -> LangGraph: planner -> researcher -> tutor | quiz | plan -> checker
        -> hybrid search (Qdrant vectors + BM25, rank fusion, optional rerank)
        -> Gemini, with Groq as backup
        -> Langfuse traces (optional)

## Skills shown

| Area | Where |
|---|---|
| Prompting and structured output | `app/rag.py`, `app/agents.py` |
| RAG, hybrid search, reranking | `app/retrieval.py`, `app/rag.py` |
| Multi-agent workflow | `app/agents.py` |
| Function calling and MCP | `app/llm.py`, `mcp_server.py` |
| Backend, APIs, streaming | `app/main.py` |
| Evaluation and observability | `scripts/evaluate.py`, `app/tracing.py`, `/metrics` |
| Deployment and optimization | `Dockerfile`, CI, `render.yaml`, cache |
| Security and reliability | `app/guard.py`, `app/reliability.py` |

## 1. Setup (Python 3.11 or newer)

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements-dev.txt
    cp .env.example .env                 # Windows: copy .env.example .env

Get a free key at https://aistudio.google.com/apikey and put it in `.env`.

## 2. Test and run

    pytest                                  # no key or internet needed
    python -m scripts.ingest --limit 80     # download SciQ and embed it
    uvicorn app.main:create_app --factory   # open http://127.0.0.1:8000

API docs are at `/docs`. Endpoints: `/ask`, `/agent`, `/agent/stream`, `/plans`,
`/metrics`, `/health`.

## 3. Evaluate

    python -m scripts.evaluate --cases 30
    python -m scripts.evaluate --cases 15 --rerank --answers 5

Results are saved in `eval_report.json`. Fill in your own numbers:

| Search method | hit@4 | MRR |
|---|---|---|
| Keyword | | |
| Vector | | |
| Hybrid | | |
| Hybrid + rerank | | |

SciQ questions were written from their passages, so scores are optimistic.

## 4. MCP server

Add this to your MCP client's configuration, using full paths
(on Windows the Python is `.venv\\Scripts\\python.exe`):

    {"mcpServers": {"studydesk": {
      "command": "/full/path/studydesk/.venv/bin/python",
      "args": ["/full/path/studydesk/mcp_server.py"]}}}

Local Qdrant storage allows one process at a time. Stop the API first, or set
`QDRANT_URL` so both can connect.

## 5. Docker

    docker compose up -d qdrant
    # set QDRANT_URL=http://localhost:6333 in .env, then ingest
    python -m scripts.ingest --limit 80
    docker compose up --build api

## 6. Deploy on Render (free)

1. Create a free cluster at https://cloud.qdrant.io
2. Put its URL and key in your local `.env`, then run ingestion once.
3. Push this folder to GitHub as its own repository.
4. In Render choose New, then Blueprint, and select the repository.
5. Enter the secret values. Render generates `APP_API_KEY`; copy it from the
   Environment tab to use the site.

The free service sleeps when idle, so the first request is slow. An idle free
Qdrant cluster is suspended. Saved study plans are lost when Render restarts.

## Known limits

- The injection filter catches only obvious attacks.
- The checker is a model too and can be wrong.
- One shared API key: there are no user accounts, and all users see all saved plans.
- Cache, rate limit and metrics are in memory, for a single server.
- Behind a hosting proxy, visitors may share one rate limit.
- Do not send private data: free tier providers may use it.

## Data

[SciQ](https://huggingface.co/datasets/allenai/sciq) by Welbl et al. (2017),
CC BY-NC 3.0 (non-commercial use only).
