# Question flow

An answer is returned only when it cites a passage that was actually retrieved.

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant RAG as RAG service
    participant R as Retriever
    participant LLM
    User->>API: POST /ask
    API->>API: Rate limit, token or API key, input filter
    alt Cached
        API-->>User: Cached answer
    else Not cached
        API->>RAG: Question
        RAG->>LLM: Embed question
        RAG->>R: Hybrid search
        R-->>RAG: Passages
        opt Passages found
            RAG->>LLM: Question and passages as JSON
            LLM-->>RAG: Answer and cited ids
        end
        RAG->>RAG: Check citations
        RAG-->>API: Cited answer or refusal
        API-->>User: Response
    end
```

Only successful answers are cached, in memory or in Redis when `REDIS_URL` is set.

[Back to README](../README.md)
