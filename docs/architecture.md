# Architecture

One FastAPI application serves two paths: `/ask` calls the RAG service directly, and `/agent` runs the multi-agent workflow.

```mermaid
flowchart LR
    U([Web page or API client]) --> API[FastAPI]
    M([MCP client]) --> MS[MCP server]
    API -->|/ask| RAG[RAG service]
    API -->|/agent| AG[LangGraph agents]
    AG --> RAG
    MS --> RAG
    MS --> ST
    AG --> ST[(Store: SQL database<br/>or JSON file)]
    API -->|accounts| ST
    AG --> CK[(Checkpoints<br/>SQLite)]
    API --> CA[(Cache and rate limit<br/>memory or Redis)]
    RAG --> RET[Hybrid retriever]
    RET --> QD[(Qdrant)]
    RET --> BM[(BM25 index<br/>in memory)]
    RAG --> LLM[Gemini<br/>Groq backup]
    AG --> LLM
    RAG -.-> LF[Langfuse<br/>optional]
```

With `DATABASE_URL` set, the store keeps users, study plans and recent chat messages in SQLite or PostgreSQL. Without it, study plans go to a JSON file and there is no chat memory.

[Back to README](../README.md)
