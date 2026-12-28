# Agent flow

The planner chooses a tool and the researcher finds passages. A specialist writes the draft and the checker reviews it.

```mermaid
flowchart TD
    S([Request]) --> P[Planner<br/>choose a tool]
    P --> R[Researcher<br/>find 4 passages]
    R --> H{Passages found?}
    H -->|No| X([Not found])
    H -->|Yes| SP[Specialist<br/>answer, quiz or plan]
    SP --> C{Checker passes?}
    C -->|Yes| OK([Return result<br/>and save if a plan])
    C -->|No, first try| SP
    C -->|No, second try| X
```

The checker first applies rules in code (citations, question count, day numbers). Only if those pass does it ask a model whether the draft follows from the passages.

[Back to README](../README.md)
