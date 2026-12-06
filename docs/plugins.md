# Plugins

To add your own Agent, Tool, Memory or Compaction, subclass the base class of the same name. Import it from `buckwheat` only; other modules can change. To use a plain Python function as a Tool, use the [`python` Tool](configuration.md#tools) instead.

[`examples/custom_plugins/plugins.py`](../examples/custom_plugins/plugins.py) has a working example of each. The [API reference](https://unbiasederudite.github.io/buckwheat/) lists every method and its arguments.

## Using a plugin

In the configuration, set `"type"` to the class's path, such as `"my_package.tools:SearchTool"`. To use a short name instead, decorate the class with its base class's `register_plugin`, such as `@Tool.register_plugin("search")`, and import its module before loading the configuration.

## Every plugin

- Declare settings as Pydantic fields: they appear in the configuration next to `type`.
- Keep other state in `PrivateAttr` fields: instances can't be changed after they're created.
- Override `check_setup` to check settings at startup, such as a path, and raise `ConfigError` if one is wrong. Don't open connections there.

## Agent

Implement `_run`. Example: `ToolLoopAgent`.

- Call the `model` you receive: it already includes the Agent's `model_params`.
- Pass `spend_ledger` to `model.acomplete`, so that the call's tokens and cost are recorded and `max_model_calls` applies. Record any other model call with `spend_ledger.record`. Such a call is never refused, but it counts toward `max_model_calls`.
- Run the tool calls yourself. Return a failed call, or a call to a Tool that wasn't offered, as a tool result with `is_error=True`: an error you don't catch fails the Turn.
- Return only the new Messages, and keep nothing between runs: the Memory is the only source of the history ([why](adr/0001-neutral-history-stateless-adapters.md)).

## Tool

Implement `description`, `input_schema` and `_call`. Example: `ShoutTool`.

- Validate the arguments in `_call`: a model can send anything.
- Raise `ToolFailedError` when the call fails. The model sees its message, so put no secrets in it.
- Don't override `call`: it applies the Tool's limits.
- Don't name an argument `config`, `run_manager`, `runtime` or `self`: LangGraph Agents may not pass them, and nothing checks this.

## Memory

Implement every method. Example: `DictMemory`.

- Raise `SessionNotFoundError` for a Session that doesn't exist.
- Store the Turn and the `context_tokens` given to `add_turn` in one step: both or neither. Keep the stored size if `context_tokens` is `None`.
- Return `None` from `get_context_tokens` when no size is stored.
- Replace the Turns and clear the context size in one step in `replace_turns`.
- Raise `SessionBusyError` from `turn_slot` if the Session is already claimed, and always release the claim. If several processes share the storage, make the claim work across them.
- Finish each write before returning, even when the Turn is cancelled: the next Turn can start right after, and a cancelled Turn is written while it's being cancelled.

## Compaction

Implement `should_compact` and `compact`. Example: `KeepLastTurn`.

- Decide in `should_compact`, which runs before each Turn: `compact` runs only if it returns `True`.
- Read `context_tokens` as the size of the context after the last completed Turn that called a model. It's `None` before the first such Turn, and after a compaction until the next such Turn.
- Call the `model` that `compact` receives: the Model named by `model_name`, or the Turn's Model if that isn't set, with the Compaction's `model_params` already included. To require a Model, declare `model_name: str` in your class.
- Return the Turns that replace **all** of the Session's Turns. Together they must carry the spend of the Turns they replace, or the Session's usage and cost shrink.
