---
status: accepted
---

# Neutral history in the SessionStore, stateless Agent plugins

A Session's history is stored in the library's own framework-neutral Message format, and the SessionStore is its only source. An Agent plugin keeps no state between Turns: each Turn, it turns the neutral Messages into the framework's types, runs the framework and turns the new Messages back.

We chose this over letting each framework keep its own state, such as a LangGraph checkpointer, so that the history lives in one place and compaction and token and cost tracking are built once for every framework.

## Considered Options

- **Framework-owned state**: gives native features such as resuming from a checkpoint, but splits the history across two places and needs compaction and tracking for each framework.

## Consequences

- Framework features that need state across Turns, such as pausing and resuming a graph, aren't available.
- Data a provider needs back with later calls, such as reasoning blocks, isn't kept in the neutral format.
