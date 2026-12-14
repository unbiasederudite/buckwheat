# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Setup in code. The library no longer has a configuration file. See [Setting up in code](docs/usage.md#setting-up-in-code).
- Deleting a conversation, with `Harness.delete_session()`.
- Each turn records the agent that ran it and its model calls.
- `CompletionRunner`, `CompletionRequest` and `Completion`, for the model calls of plugins, and `Conversation` and `ModelCall`, which are now public.
- Model settings for one turn, with `model_params` of `run_turn`.
- The log event `turn_save_finished`, for storing a turn.

### Changed

- **Breaking:** `PythonTool.function` and `LangGraphAgent.entrypoint` take a function only, not a `module:name` text. Import the function and pass it.
- **Breaking:** a Compactor implements `compact`, not `_compact`: the public `compact` was only a wrapper that called it. Rename the method in your Compactors.
- **Breaking:** many names changed, such as `SessionManager` to `Harness`, the `Compaction` plugin to `Compactor` (`Compaction` is now the record of replaced Turns), `CompactionFailedError` to `CompactorFailedError`, `litellm_model_id` to `litellm_id`, `Memory` to `SessionStore`, `send_turn` to `run_turn`, `history()` to `get_messages()` and `Part` to `MessagePart`. See the [API reference](https://unbiasederudite.github.io/buckwheat/).
- **Breaking:** a conversation no longer belongs to one agent: you pass the agent to each turn, and `Harness` takes only a session store: `Harness(session_store)`, not `Harness(agents, session_store)`.
- **Breaking:** custom agent, session store and compactor plugins must be updated. See [Plugins](docs/plugins.md).
- **Breaking:** a plugin checks its settings when it is created: a wrong setting raises Pydantic's `ValidationError`.
- An Agent that raises an error that is not the package's own is now reported as `AgentFailedError`, so a plugin doesn't need to wrap its errors.
- A failed or cancelled Turn that cannot be stored now raises its own error, not the store's, which is in the log.
- A `ToolFailedError` raised by the function of a `PythonTool` now reaches the model as it is.
- **Breaking:** the message of an error of a run no longer holds its cause's type or text: `TurnFailedError` says `Cannot run turn`, and the model sees `Cannot run tool` when a `PythonTool`'s function crashes. The reason is in `__cause__` and in the log.
- **Breaking:** an Agent or Compactor now receives a `completion_runner` and a `model`, and makes its model calls with `await completion_runner.arun(CompletionRequest(model, instructions, messages, tools))`. It records each call and returns a `Completion` with the reply as `message` and the recorded `call`. `spend_ledger` is no longer passed and `SpendLedger` is removed, and `Model` no longer makes calls.
- **Breaking:** a Compactor's `should_compact` no longer receives `context_size`: read `conversation.context_size`.
- **Breaking:** usage and cost are now one total, `spend`, read with `get_spend()`, and output tokens no longer include reasoning tokens.
- **Breaking:** the compaction summary is no longer part of the conversation's messages.
- **Breaking:** failed and cancelled turns are stored only if a model replied, and without the error message.
- **Breaking:** conversations stored by an earlier version must be converted.
- **Breaking:** some log events, fields and logger names changed, such as the fields `requested_model_id` and `answered_model_id` of `model_call_finished`, which are now `requested_litellm_id` and `responded_model_id`.

### Removed

- **Breaking:** the `startup` log event: a `Harness` logs nothing when it is created.
- **Breaking:** `JsonFormatter` and `TextFormatter`: how a log is written is the application's choice. The fields of an event are attributes of each log record; use any formatter that writes them, such as python-json-logger.
- **Breaking:** the configuration: `load_config`, `build_harness`, `Config`, `PluginRegistry`, the `type` names of plugins and the JSON format. Create the objects in code and pass them to a `Harness` ([why](docs/adr/0007-no-configuration-in-the-library.md)). The quick start now builds its Agent in `examples/quick_start/main.py`.
- **Breaking:** `ConfigError` and `NotAllowedError`. A wrong setting raises a `ValueError`: a plugin that fails its check. A Compactor whose Model has no context window fails the Turn with `TurnFailedError`, with the `ValueError` as its cause. Wrong arguments in code, such as a blank message, raise `ValueError`.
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
