# StudyDesk AI

[![CI](https://github.com/anil-67140/ai_studydesk/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/ai_studydesk/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A study assistant that answers science questions with sources, makes multiple choice quizzes and builds day-by-day study plans.

## Features

- **Multi-agent workflow (LangGraph):** planner, researcher, specialist and checker, with parallel retrieval, saved checkpoints and a model call limit
- **Human approval and memory:** optional approval before saving a plan, and memory of recent requests
- **Accounts:** optional login with private study plans (SQLite or PostgreSQL)
- **Checked output:** code rules and a model review; one retry, and failed drafts are never returned or saved
- **Hybrid search:** Qdrant vectors and BM25, merged with rank fusion, with optional LLM reranking
- **Function calling:** the planner picks one of three tools with validated arguments
- **Model fallback:** Gemini for chat, with Groq as an optional backup
- **API protections:** API key or login, rate limit, input filter and response cache (optionally in Redis)
- **Interfaces:** web page, REST API with streaming, and an MCP server
- **Engineering:** 43 tests that need no API key, CI, Docker, Render blueprint and optional Langfuse tracing

## Agent workflow

```mermaid
flowchart LR
  P[Planner + memory] --> R[Parallel retrieval] --> S[Specialist] --> C[Checker]
  C -- retry once --> S
  C -- answer or quiz --> O[Result]
  C -- study plan --> A{Approval if enabled} --> D[(Saved per user)]
```

Optional settings: `DATABASE_URL` (memory, private plans), `JWT_SECRET` (accounts via `/auth/register` and `/auth/login`), `REDIS_URL` (shared cache and rate limit), `APPROVE_PLANS=true` (approve with `POST /approvals/{thread_id}`). Checkpoints are stored in SQLite. Token counts in `/metrics` are estimates. The web page supports login, quizzes, plan approval, saved plans and usage counts.

## Agent evaluation, resume and cost

`python -m scripts.evaluate_agents` reports routing accuracy, checker error detection, answer correctness and workflow success. A failed run returns a `thread_id`; continue it with `POST /resume/{thread_id}`. Set `PRICE_INPUT_PER_MILLION` and `PRICE_OUTPUT_PER_MILLION` to your model's prices to track cost.

## Extended evaluation

`python -m scripts.evaluate_v2` reports Recall@4, Precision@4, NDCG@4, MRR, tool choice and faithfulness on `eval/questions.json`. Load test: `locust -H http://127.0.0.1:8000`.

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
| Storage and accounts | SQLite or PostgreSQL, Redis, PyJWT |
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
| POST | `/auth/register`, `/auth/login` | Accounts (when `JWT_SECRET` is set) |
| POST | `/approvals/{thread_id}` | Approve or reject saving a plan |
| POST | `/resume/{thread_id}` | Continue a failed run |
| GET | `/config` | Whether accounts are on |
| GET | `/metrics` | Request counters |
| GET | `/health` | Status and passage count |

Interactive docs are at `/docs`. Without accounts, a set `APP_API_KEY` must be sent in the `X-API-Key` header. With `JWT_SECRET` set, send `Authorization: Bearer <token>` instead.

## Testing and evaluation

```bash
pytest                                                      # no key or internet needed
python -m scripts.evaluate --cases 30                       # hit@4 and MRR
python -m scripts.evaluate --cases 15 --rerank --answers 5  # adds reranking and answer checks
python -m scripts.evaluate_v2                               # independent questions
```

Results are saved in `eval_report.json` and `eval_report_v2.json`. Stop the API first if you use local storage.

### Results

| Metric | Score | Cases |
|---|---|---|
| Recall@4 | 0.85 | 8 |
| Precision@4 | 0.34 | 8 |
| NDCG@4 | 0.72 | 8 |
| MRR | 0.72 | 8 |
| Faithfulness (LLM judge) | 1.00 | 3 |
| Citation accuracy | 1.00 | up to 3 |
| Tool choice accuracy | 1.00 | 3 |

The questions are hand-written and relevance is decided by keyword matching. The samples are very small, so treat these scores as indicative.

On SciQ questions, all search methods scored 1.0 for hit@4 and MRR. Those questions were written from the indexed passages, so that result is optimistic.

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
  factory.py       wires the services together
  config.py        settings
  schemas.py       input and output models
  agents.py        LangGraph workflow
  rag.py           cited answering
  retrieval.py     hybrid search
  llm.py           Gemini and Groq clients
  reliability.py   fallback, cache, rate limit, metrics
  guard.py         input filter
  tools.py         study plans in a JSON file
  store.py         users, plans and memory in SQL
  shared.py        Redis cache and rate limiter
  meter.py         token, cost and call limits
  tracing.py       Langfuse tracing
  static/          web page
scripts/           ingestion and evaluation
eval/              evaluation questions
tests/             test suite
mcp_server.py      MCP tools
docs/              diagrams
```

## Limitations

- The injection filter catches only obvious attacks
- The checker is a model too and can be wrong
- Without `JWT_SECRET`, all users share saved plans
- Metrics are in memory; cache and rate limit are too unless `REDIS_URL` is set
- Memory covers only recent requests, and token counts are estimates
- Behind a hosting proxy, visitors may share one rate limit
- Do not send private data: free tier providers may use it

## Data

[SciQ](https://huggingface.co/datasets/allenai/sciq) by Welbl et al. (2017), CC BY-NC 3.0 (non-commercial use only).
