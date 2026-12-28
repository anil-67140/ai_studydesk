# Deployment

The API runs in one container with a single worker. Qdrant is a local container or a hosted cluster.

```mermaid
flowchart TD
    subgraph Local[Docker Compose]
        A1[API container] --> Q1[(Qdrant container)]
    end
    subgraph Cloud[Render and Qdrant Cloud]
        A2[Web service<br/>API key required] --> Q2[(Qdrant cluster)]
    end
```

Both setups call Gemini, and Groq if configured. On each push and pull request, GitHub Actions runs the tests and builds the Docker image.

## Docker

```bash
docker compose up -d qdrant
# set QDRANT_URL=http://localhost:6333 in .env
python -m scripts.ingest --limit 80
docker compose up --build api
```

## Render

1. Create a free cluster at <https://cloud.qdrant.io>.
2. Put its URL and key in your local `.env`, then run ingestion once.
3. In Render choose New, then Blueprint, and select the repository.
4. Enter the secret values. Render generates `APP_API_KEY`; copy it from the Environment tab to use the site.

The free service sleeps when idle, so the first request is slow. An idle free Qdrant cluster is suspended. Saved study plans are lost when Render restarts.

[Back to README](../README.md)
