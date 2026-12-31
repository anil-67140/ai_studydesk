# Agent flow

```mermaid
flowchart TD
    U([Request + recent history]) --> P[Planner picks a tool]
    P --> R[Researcher: two searches in parallel]
    R -->|Nothing found| F([Refusal])
    R --> S[Specialist: tutor, quiz or plan]
    S --> C{Checker passes?}
    C -->|No, first time| S
    C -->|No, second time| F
    C -->|Yes: answer or quiz| OK([Return result])
    C -->|Yes: study plan| H{Approval enabled?}
    H -->|No| D[(Save for this user)]
    H -->|Yes| W[Pause and wait]
    W -->|Approved| D
    W -->|Rejected| N([Not saved])
```

The checker applies code rules first (citations, question count, day numbers), then asks the model to verify the draft against the passages.

## Approval and resume

Every step is saved as a checkpoint, identified by a `thread_id`.

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant AG as Agent graph
    participant CK as Checkpoints
    User->>API: POST /agent
    API->>AG: Run
    AG->>CK: Save after each step
    alt A model call fails
        API-->>User: 503 with thread_id
        User->>API: POST /resume/{thread_id}
        API->>AG: Continue from the last saved step
    else A plan needs approval
        API-->>User: Draft plan with thread_id
        User->>API: POST /approvals/{thread_id}
        API->>AG: Save or discard
    end
    AG-->>API: Result
    API-->>User: Response
```

Only the user who started a run can resume or approve it. A run makes at most 8 model calls. `/agent/stream` does not return a `thread_id` when it fails.

[Back to README](../README.md)
