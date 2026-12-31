# Security and reliability

Requests to `/ask` and `/agent` pass these checks before a model is used.

```mermaid
flowchart TD
    Q([Request]) --> RL{Within rate limit?}
    RL -->|No| E429([429])
    RL -->|Yes| M{Accounts enabled?}
    M -->|Yes| T{Valid token?}
    M -->|No| K{API key valid,<br/>if set?}
    T -->|No| E401([401])
    K -->|No| E401
    T -->|Yes| IF{Input looks safe?}
    K -->|Yes| IF
    IF -->|No| E400([400])
    IF -->|Yes| G[Call Gemini]
    G -->|Success| OK([Continue])
    G -->|Fails| B{Groq configured?}
    B -->|Yes| GQ[Call Groq]
    B -->|No| E503([503])
    GQ -->|Success| OK
    GQ -->|Fails| E503
```

- Accounts are on when `JWT_SECRET` (32 or more characters) and `DATABASE_URL` are set. Passwords are hashed with scrypt and tokens last one hour.
- `/ask` also accepts the shared API key when accounts are on. `/agent` and `/plans` need a user token.
- The fallback covers chat calls only. Embeddings always use Gemini, because vectors from different models cannot be mixed.
- On `/agent/stream`, a model failure is sent as an error event.

[Back to README](../README.md)
