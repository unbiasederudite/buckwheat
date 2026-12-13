# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Setup in code, without a configuration file. See [Setting up in code](docs/usage.md#setting-up-in-code).
- Deleting a conversation, with `Harness.delete_session()`.
- Each turn records the agent that ran it and its model calls.

### Changed

- **Breaking:** many names changed, such as `SessionManager` to `Harness`, `Memory` to `SessionStore`, `send_turn` to `run_turn`, `history()` to `get_messages()` and `Part` to `MessagePart`. See the [API reference](https://unbiasederudite.github.io/buckwheat/).
- **Breaking:** the configuration format changed: `memory` is now `session_store`, `model_name` is `model`, `litellm_model_id` is `litellm_id`, `tool_names` is `tools`, a tool's `path` is `function`, and compaction is set on each agent as `compactor`.
- **Breaking:** a conversation no longer belongs to one agent: you pass the agent to each turn.
- **Breaking:** custom agent, session store and compactor plugins must be updated. See [Plugins](docs/plugins.md).
- **Breaking:** an Agent or Compactor now receives a `completion_runner` and a `model`, and makes its model calls with `completion_runner.run(CompletionRequest(model, instructions, messages, tools))`. It records each call and returns a `Completion` with the reply as `message` and the recorded `call`. `spend_ledger` is no longer passed and `SpendLedger` is gone, and `Model` no longer makes calls.
- **Breaking:** a Compactor's `should_compact` no longer receives `context_size`: read `conversation.context_size`.
- **Breaking:** usage and cost are now one total, `spend`, read with `get_spend()`, and output tokens no longer include reasoning tokens.
- **Breaking:** the compaction summary is no longer part of the conversation's messages.
- **Breaking:** failed and cancelled turns are stored only if a model replied, and without the error message.
- **Breaking:** conversations stored by an earlier version must be converted.
- **Breaking:** some log events, fields and logger names changed, such as the fields `requested_model_id` and `answered_model_id` of `model_call_finished`, which are now `requested_litellm_id` and `responded_model_id`.

### Removed

- **Breaking:** the limit on message length, `max_user_message_chars`.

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
