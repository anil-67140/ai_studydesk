# Security and reliability

Requests to `/ask` and `/agent` pass these checks before a model is used.

```mermaid
flowchart TD
    Q([Request]) --> RL{Within rate limit?}
    RL -->|No| E429([429])
    RL -->|Yes| K{API key valid,<br/>if required?}
    K -->|No| E401([401])
    K -->|Yes| IF{Input looks safe?}
    IF -->|No| E400([400])
    IF -->|Yes| G[Call Gemini]
    G -->|Success| OK([Continue])
    G -->|Fails| B{Groq configured?}
    B -->|Yes| GQ[Call Groq]
    B -->|No| E503([503])
    GQ -->|Success| OK
    GQ -->|Fails| E503
```

The fallback covers chat calls only. Embeddings always use Gemini, because vectors from different models cannot be mixed. On `/agent/stream`, a model failure is sent as an error event.

[Back to README](../README.md)
