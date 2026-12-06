# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** the `max_user_message_chars` setting is removed, so a configuration that sets it is rejected. Check the length of a message in your application before you send it. A blank message is still refused.
- **Breaking:** `SessionManager` is now `Harness`, and `build_session_manager` is `build_harness`. The `session_created` event now comes from the logger `buckwheat.harness`.
- **Breaking:** the `Session` constructor takes a `turn_runner` instead of `compaction`. Get Sessions from a `Harness`, which builds them.
- A Turn that offers the same Tool twice is refused with a `NotAllowedError`. Before, the duplicate was stored in `offered_tool_names` and ignored.
- **Breaking:** a Memory plugin has no `set_context_tokens`. `add_turn` takes `context_tokens` and stores the Turn and the size in one step.
- The `turn_finished` event now comes from the logger `buckwheat.turn_saver` and `compaction_finished` from `buckwheat.compactor`, not `buckwheat.session`. Filters on the `buckwheat` logger are not affected.

## [0.1.1] - 2026-12-03

### Added

- Install from PyPI: `pip install "buckwheat[langgraph]"`.

## [0.1.0] - 2026-12-03

The first version of Buckwheat, a multi-framework agent harness library. It currently supports LangGraph.

### Added

- Support for LangGraph agents (requires the `langgraph` extra), models through LiteLLM and Python functions as tools.
- Conversations with an agent. You can choose a different model or tools for each turn.
- Setup from a JSON file or a Python dictionary. Settings and the names they refer to are checked before the first conversation.
- Support for your own agent, tool, memory and compaction plugins.
- Token usage and estimated cost for each turn and conversation.
- Optional compaction, which replaces older turns with a summary to shorten the history.
- Optional limits on message length, model calls per turn, tool running time and tool result length.
- Failed and cancelled turns are stored with their token usage and cost, but aren't part of the conversation history.
- Specific errors for invalid configurations, unknown names, busy conversations and failed turns.
- Logging through Python's `logging` module, in JSON or text format.
- Built-in in-memory storage. Conversations are lost when the program stops.

[Unreleased]: https://github.com/unbiasederudite/buckwheat/compare/v0.1.1...dev
[0.1.1]: https://github.com/unbiasederudite/buckwheat/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/unbiasederudite/buckwheat/releases/tag/v0.1.0
