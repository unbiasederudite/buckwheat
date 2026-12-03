---
status: accepted
---

# Compaction replaces Turns in the Memory, without keeping the originals

The Memory holds what the model works with, not an archive of the conversation: the Turns a Compaction returns replace all of a Session's Turns. [Compaction](../usage.md#compaction) describes what this means for a conversation.

We chose this because `send_turn` returns each user message and its reply, so an application that needs the full conversation can save it as it goes.

## Considered Options

- **Keep the originals beside the shortened history**: the full history could be shown later, but the Memory would hold two versions of one conversation, and every Memory plugin would have to store both.

## Consequences

- Keeping the originals later needs a change to the Memory contract and to every Memory plugin.
