# Retrieval pipeline

Passages are embedded once. Each search runs vector and keyword ranking, then merges them with reciprocal rank fusion (RRF).

```mermaid
flowchart TD
    subgraph Ingestion
        D[SciQ passages] --> CL[Clean and remove duplicates]
        CL --> EM[Gemini embeddings]
        EM --> QD[(Qdrant)]
    end
    subgraph Search
        Q([Question]) --> V[Vector ranking]
        Q --> K[BM25 keyword ranking]
        V --> F[RRF fusion]
        K --> F
        F --> IF[Drop passages that look<br/>like injected instructions]
        IF --> RR{Rerank enabled?}
        RR -->|Yes| L[LLM reorders passages]
        RR -->|No| T[Top passages]
        L --> T
    end
    QD -.-> V
    QD -.->|loaded at startup| K
```

Reranking is off by default. If it fails, the search order is kept. Restart the API after ingesting so the keyword index is rebuilt.

[Back to README](../README.md)
