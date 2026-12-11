---
status: accepted
---

# Compaction replaces Turns in the SessionStore, without keeping the originals

The SessionStore holds what the model works with, not an archive of the conversation: the Conversation a Compactor returns replaces the Session's. Removed Turns are recorded as a Compaction: what stands in for them and what they spent. It is not a Turn. [Compaction](../usage.md#compaction) describes what this means for a conversation.

We chose this because `run_turn` returns each user message and its reply, so an application that needs the full conversation can save it as it goes.

## Considered Options

- **Keep the originals beside the shortened history**: the full history could be shown later, but the SessionStore would hold two versions of one conversation, and every SessionStore plugin would have to store both.

## Consequences

- Keeping the originals later needs a change to the SessionStore contract and to every SessionStore plugin.
