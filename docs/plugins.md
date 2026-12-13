# Plugins

To add your own Agent, Tool, SessionStore or Compactor, subclass the base class of the same name. Import it from `buckwheat` only; other modules can change. To use a plain Python function as a Tool, use the [`python` Tool](configuration.md#tools) instead.

[`examples/custom_plugins/plugins.py`](../examples/custom_plugins/plugins.py) has a working example of each. The [API reference](https://unbiasederudite.github.io/buckwheat/) lists every method and its arguments.

## Using a plugin

In the configuration, set `"type"` to the class's path, such as `"my_package.tools:SearchTool"`. To use a short name instead, decorate the class with the `register` of its base class's `registry`, such as `@Tool.registry.register("search")`, and import its module before loading the configuration.

## Every plugin

- Declare settings as Pydantic fields: they appear in the configuration next to `type`.
- Keep other state in `PrivateAttr` fields: instances can't be changed after they're created.
- Override `check_setup` to check settings at startup, such as a path, and raise `ConfigError` if one is wrong. Don't open connections there.

## Agent

Implement `_run`. Example: `ToolLoopAgent`.

- An Agent has a `name`, a default `model` and default `tools`; they are objects, not names.
- Use the `model` and `tools` you receive, not `self.model` and `self.tools`: those are only the defaults, and the `model` you receive already includes the Agent's `model_params`.
- Make every model call through the `completion_runner` you receive (`completion_runner.run(CompletionRequest(model, ...))`, with the `model` you receive; it returns a `Completion` with the reply as `message` and the recorded `call`): it records the call's tokens and cost and applies `max_model_calls`. Calls made another way are not supported.
- Run the tool calls yourself. Return a failed call, or a call to a Tool that wasn't offered, as a tool result with `is_error=True`: an error you don't catch fails the Turn.
- Return at least one Message: a Turn without any counts as failed, so returning none is an error.
- Return only what was said, not the verdict of a check, router or grader: it would be read as part of the answer.
- Keep the `id` of each reply you return, also if you convert it: it links the reply to its model call, which `context_size` needs.
- Return only the new Messages, and keep nothing between runs: the SessionStore is the only source of the conversation ([why](adr/0001-neutral-history-stateless-adapters.md)).

## Tool

Implement `description`, `input_schema` and `_call`. Example: `ShoutTool`.

- A Tool has a `name`, which a model calls it by. In the configuration it is the key of the entry.
- Validate the arguments in `_call`: a model can send anything.
- Raise `ToolFailedError` when the call fails. The model sees its message, so put no secrets in it.
- Don't override `call`: it applies the Tool's limits.
- Don't name an argument `config`, `run_manager`, `runtime` or `self`: a LangGraph Agent refuses a Tool that has one.

## SessionStore

Implement every method. Example: `DictSessionStore`.

- Raise `SessionNotFoundError` for a Session that doesn't exist.
- Store a Session's `Conversation` whole: its `compaction` and its Turns, each with its `model_calls`. `add_turn` leaves the `compaction` as it is, and `set_conversation` replaces both.
- Raise `SessionBusyError` from `claim_session` if the Session is already claimed, and always release the claim, also of a Session that was deleted while claimed. If several processes share the storage, make the claim work across them.
- Finish each write before returning, even when the Turn is cancelled: the next Turn can start right after, and a cancelled Turn is written while it's being cancelled.

## Compactor

Implement `should_compact` and `_compact`. Example: `KeepLastTurn`.

- Decide in `should_compact`, which runs before each Turn: `_compact` runs only if it returns `True`.
- Read `conversation.context_size` as the tokens of the newest completed Turn that has a model's reply ([how it is counted](usage.md#compaction)). It's `None` until a kept Turn has one. After a compaction it's the size from before, until the next such Turn.
- Make the calls of `_compact` through the `completion_runner` it receives, with the `model` it receives: the Compactor's own `model`, or the Turn's Model if that isn't set, with the Compactor's `model_params` already included.
- Return the `Conversation` that replaces the Session's. Put what stands in for removed Turns in its `compaction`, a `Compaction`: an optional `summary` message for the model, and the `spend` of what you removed.
- Read the past from `conversation.context`, which starts with the summary of an earlier compaction. `conversation.messages` leaves it out, so a summary built from it loses what was compacted before.
- Don't make Turns: a Turn is only what a user sent and an Agent answered.
- The new Conversation's `spend` must include the old one's, or the Session's total spend shrinks.
