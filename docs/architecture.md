# Architecture

One FastAPI application serves two paths: `/ask` calls the RAG service directly, and `/agent` runs the multi-agent workflow.

```mermaid
flowchart LR
    U([Browser or API client]) --> API[FastAPI]
    M([MCP client]) --> MS[MCP server]
    API -->|/ask| RAG[RAG service]
    API -->|/agent| AG[LangGraph agents]
    AG --> RAG
    MS --> RAG
    MS --> PL[(Study plans<br/>JSON file)]
    AG --> PL
    RAG --> RET[Hybrid retriever]
    RET --> QD[(Qdrant)]
    RET --> BM[(BM25 index<br/>in memory)]
    RAG --> LLM[Gemini<br/>Groq backup]
    AG --> LLM
    RAG -.-> LF[Langfuse<br/>optional]
```

[Back to README](../README.md)
