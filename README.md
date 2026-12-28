# StudyDesk AI

[![CI](https://github.com/anil-67140/ai_studydesk/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/ai_studydesk/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A study assistant that answers science questions with sources, makes multiple choice quizzes and builds day-by-day study plans.

## Features

- **Multi-agent workflow (LangGraph):** planner, researcher, specialist and checker
- **Checked output:** code rules and a model review; one retry, and failed drafts are never returned or saved
- **Hybrid search:** Qdrant vectors and BM25, merged with rank fusion, with optional LLM reranking
- **Function calling:** the planner picks one of three tools with validated arguments
- **Model fallback:** Gemini for chat, with Groq as an optional backup
- **API protections:** API key, rate limit, input filter and response cache
- **Interfaces:** web page, REST API with streaming, and an MCP server
- **Engineering:** 35 tests that need no API key, CI, Docker, Render blueprint and optional Langfuse tracing

## Documentation

| Page | What it covers |
|---|---|
| [Architecture](docs/architecture.md) | Components and how they connect |
| [Agent flow](docs/agent-flow.md) | Planner, researcher, specialist and checker |
| [Retrieval pipeline](docs/retrieval-pipeline.md) | Ingestion and hybrid search |
| [Question flow](docs/question-flow.md) | What happens in an `/ask` request |
| [Security and reliability](docs/security-and-reliability.md) | Request checks and model fallback |
| [Deployment](docs/deployment.md) | Docker and Render |

## Tech stack

| Area | Tools |
|---|---|
| API | FastAPI, Pydantic |
| Agents | LangGraph |
| Models | Gemini (chat and embeddings), Groq (backup chat) |
| Retrieval | Qdrant, rank-bm25 |
| Tooling | pytest, GitHub Actions, Docker, Langfuse |

## Quick start

Requires Python 3.11 or newer and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/anil-67140/ai_studydesk.git
cd ai_studydesk
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                 # Windows: copy .env.example .env
```

Put `GEMINI_API_KEY` in `.env`, then:

```bash
python -m scripts.ingest --limit 80       # download SciQ and embed it
uvicorn app.main:create_app --factory     # open http://127.0.0.1:8000
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/ask` | Cited answer to a question |
| POST | `/agent` | Answer, quiz or study plan |
| POST | `/agent/stream` | Same, with progress events |
| GET | `/plans` | Saved study plans |
| GET | `/metrics` | Request counters |
| GET | `/health` | Status and passage count |

Interactive docs are at `/docs`. When `APP_API_KEY` is set, send it in the `X-API-Key` header (not needed for `/health`).

## Testing and evaluation

```bash
pytest                                                      # no key or internet needed
python -m scripts.evaluate --cases 30                       # hit@4 and MRR
python -m scripts.evaluate --cases 15 --rerank --answers 5  # adds reranking and answer checks
```

Results are saved in `eval_report.json`. SciQ questions were written from their passages, so scores are optimistic. Stop the API first if you use local storage.

## MCP server

Tools: `search_material`, `save_study_plan`, `list_study_plans`. Add this to your MCP client, using full paths (on Windows the Python is `.venv\\Scripts\\python.exe`):

```json
{"mcpServers": {"studydesk": {
  "command": "/full/path/ai_studydesk/.venv/bin/python",
  "args": ["/full/path/ai_studydesk/mcp_server.py"]}}}
```

Local Qdrant storage allows one process at a time. Stop the API first, or set `QDRANT_URL` so both can connect.

## Project structure

```
app/
  main.py          API
  agents.py        LangGraph workflow
  rag.py           cited answering
  retrieval.py     hybrid search
  llm.py           Gemini and Groq clients
  reliability.py   fallback, cache, rate limit, metrics
  guard.py         input filter
  tools.py         study plan storage
  static/          web page
scripts/           ingestion and evaluation
tests/             test suite
mcp_server.py      MCP tools
docs/              diagrams
```

## Limitations

- The injection filter catches only obvious attacks
- The checker is a model too and can be wrong
- One shared API key: no user accounts, and all users see all saved plans
- Cache, rate limit and metrics are in memory, for a single server
- Behind a hosting proxy, visitors may share one rate limit
- Do not send private data: free tier providers may use it

## Data

[SciQ](https://huggingface.co/datasets/allenai/sciq) by Welbl et al. (2017), CC BY-NC 3.0 (non-commercial use only).
