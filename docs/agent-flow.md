# Agent flow

```mermaid
flowchart TD
  U[Request + recent history] --> P[Planner picks a tool]
  P --> R[Parallel retrieval]
  R -- nothing found --> E[End]
  R --> S[Specialist] --> C[Checker]
  C -- fail, one retry --> S
  C -- approved study plan --> H{Human approval, if enabled}
  H -- yes --> D[(Save for this user)]
  H -- no --> E
```
