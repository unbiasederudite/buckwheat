---
status: superseded by 0006
---

# A failed Turn is stored with its error and spend, without response messages

A Turn that fails or is cancelled after it has started is stored, so that the Session's usage and cost stay right. [Errors](../usage.md#errors) and [Tokens and cost](../usage.md#tokens-and-cost) describe what users see.

## Considered Options

- **Keep the messages produced before the failure**: nothing would read them, because the history leaves out failed Turns.
