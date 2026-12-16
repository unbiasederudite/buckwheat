# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-16

### Added

- OpenTelemetry tracing, with the new dependency `opentelemetry-api`. See [Tracing](docs/usage.md#tracing).
- `cache_read_tokens` and `cache_write_tokens` in `Spend`.
- `tool_call_names` in the `model_call_finished` log event.

### Changed

- **Breaking:** a `SessionStore` with a column per `Spend` field needs the two new ones.
- If you use LiteLLM's `otel` callback, set `USE_OTEL_LITELLM_REQUEST_SPAN=true`.

## [0.3.0] - 2026-12-16

### Added

- `LangChainAgent`, which runs LangChain's agent loop with optional LangChain middleware. Install `buckwheat[langchain]`. See [Using a LangChain Agent](docs/usage.md#using-a-langchain-agent).
- `LangChainModel` and `LangChainTool`, for graphs that bring their own models and tools. See [Writing a LangGraph Agent](docs/usage.md#writing-a-langgraph-agent).
- The public class `ToolDefinition`. `CompletionRequest.tools` now takes any of them, not only a `Tool`.
- The example [static_and_dynamic](examples/static_and_dynamic/).

### Changed

- **Breaking:** `LangGraphAgent(function=...)` replaces `entrypoint`.
- **Breaking:** `llm.bind_tools` takes only `LangChainTool` objects, such as those in `tools`, and refuses two with the same name.
- **Breaking:** `llm` works only while a Turn runs the graph, so a thread that the graph's code starts itself can't call it.
- **Breaking:** a Tool's name is at most 64 letters, digits, `_` and `-`.
- **Breaking:** an Agent's `instructions` can't be empty.
- **Breaking:** `PythonTool` refuses a generator function and a parameter named `self`.
- An Agent accepts a Tool with a parameter named `config`, `run_manager` or `runtime`. Calls to one with `config` or `run_manager` fail.
- `llm` accepts `tool_choice`, and its replies carry `usage_metadata` and the `model_name`.
- The Messages a graph gets keep their ids.
- System messages that a graph adds are joined to the instructions with a blank line, not a space.
- The examples use newer OpenAI models.

### Fixed

- The error for a wrong `function` could show the values held by a `partial` or a callable object.

## [0.2.0] - 2026-12-15

### Added

- Setup in code: create the objects and pass them to a `Harness`. See [Setting up in code](docs/usage.md#setting-up-in-code).
- `Harness.delete_session()` (it logs `session_deleted`) and `model_params` in `run_turn`.
- A Turn records its `agent_name` and `model_calls`. A Message has an `id`.
- The public classes `CompletionRunner`, `CompletionRequest`, `Completion`, `Conversation` and `ModelCall`.
- The log event `turn_save_finished`.

### Changed

- **Breaking:** you give the agent to each turn: `Harness(session_store)` and `session.run_turn(agent, prompt)`.
- **Breaking:** an Agent holds objects, not names. It has a `name`, and `model` (a `Model`), `tools` and `compactor` replace `model_name` and `tool_names`. A Tool has a `name`. A Compactor has an optional `model`.
- **Breaking:** custom plugins must be updated. See [Plugins](docs/plugins.md).
  - An Agent or Compactor gets a `completion_runner` and a `model`: `CompletionRunner.run` and `arun` replace `Model.complete` and `acomplete`. A Compactor implements `compact`.
  - A SessionStore keeps a `Conversation`, not Turns and context sizes.
- **Breaking:** `PythonTool(function=...)` (was `path`) and `LangGraphAgent.entrypoint` take a function, not a `module:name` text.
- **Breaking:** renamed: `SessionManager` to `Harness`, `Memory` to `SessionStore`, `InMemoryMemory` to `InMemorySessionStore`, the `Compaction` plugin to `Compactor` (`Compaction` is now the record of replaced Turns), `SummarizeCompaction` to `SummarizeCompactor`, `CompactionFailedError` to `CompactorFailedError`, `Part` to `MessagePart`, `litellm_model_id` to `litellm_id`, `send_turn` to `run_turn`, `history()` to `get_messages()`, `list_sessions()` to `get_sessions()`, `session_id` and `turn_id` to `id`. The modules `buckwheat.compaction` and `buckwheat.memory` are now `buckwheat.compactors` and `buckwheat.session_stores`.
- **Breaking:** usage and cost are one `Spend` (`input_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd`), read with `get_spend()`. `Usage` and `Cost` are removed. Output tokens no longer include reasoning tokens. A Turn's `spend` is one `Spend`, not a dict by model: see `model_calls`.
- **Breaking:** a Turn no longer has `requested_model_id`, `offered_tool_names` or `error_message`.
- **Breaking:** a plugin checks its settings when it is created. A wrong setting raises `ValueError` or Pydantic's `ValidationError`.
- **Breaking:** an error message no longer holds its cause's type or text. `TurnFailedError` says `Cannot run turn`, and the model sees `Cannot run tool` when a `PythonTool` function crashes. The reason is in `__cause__` and in the log.
- **Breaking:** a failed or cancelled turn is stored only if a model replied. The compaction summary is no longer in the messages. Conversations stored by an earlier version must be converted.
- **Breaking:** log fields changed: `requested_model_id` is now `requested_litellm_id` and `answered_model_id` is now `responded_model_id`. The events with tokens also have `reasoning_tokens`.
- An Agent error that is not the package's own is reported as `AgentFailedError`.

### Removed

- **Breaking:** the configuration: `load_config`, `build_session_manager`, `Config`, plugin `type` names, the JSON format, `ConfigError` and `NotAllowedError` ([why](docs/adr/0007-no-configuration-in-the-library.md)).
- **Breaking:** the `startup` log event, `JsonFormatter` and `TextFormatter`. Use any formatter that writes the fields of a log record, such as python-json-logger.
- **Breaking:** `max_user_message_chars` and `SpendLedger`.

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

[Unreleased]: https://github.com/unbiasederudite/buckwheat/compare/v0.4.0...dev
[0.4.0]: https://github.com/unbiasederudite/buckwheat/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/unbiasederudite/buckwheat/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/unbiasederudite/buckwheat/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/unbiasederudite/buckwheat/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/unbiasederudite/buckwheat/releases/tag/v0.1.0
