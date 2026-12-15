# Plugins

To add your own Agent, Tool, SessionStore or Compactor, subclass the base class of the same name. Import it from `buckwheat` only; other modules can change. To use a plain Python function as a Tool, use `PythonTool` instead ([its rules](usage.md#settings-worth-knowing)).

The folder [`examples/custom_plugins/`](../examples/custom_plugins) has a working example of each: [`agent.py`](../examples/custom_plugins/agent.py), [`tool.py`](../examples/custom_plugins/tool.py), [`compactor.py`](../examples/custom_plugins/compactor.py) and [`session_store.py`](../examples/custom_plugins/session_store.py). The [API reference](https://unbiasederudite.github.io/buckwheat/) lists every method and its arguments.

## Using a plugin

Create it and pass it on: a Tool in an Agent's `tools`, a Compactor as an Agent's `compactor`, a SessionStore to the `Harness`, and an Agent to `session.run_turn`.

## Every plugin

- Declare settings as Pydantic fields.
- Keep other state in `PrivateAttr` fields: instances can't be changed after they're created.
- Override `check_setup` to check settings when the plugin is created, such as a path, and raise `ValueError` if one is wrong. Don't open connections there. Creating the plugin then raises Pydantic's `ValidationError`, which is a `ValueError` too.

## Agent

Implement `_run`. Example: `ToolLoopAgent`.

- An Agent has a `name`, a default `model` and default `tools`; they are objects, not names.
- Use the `model` and `tools` you receive, not `self.model` and `self.tools`: those are only the defaults, and the `model` you receive is the Turn's Model with the `model_params` of the Agent and of the Turn already added.
- Make every model call through the `completion_runner` you receive, with the `model` you receive: `await completion_runner.arun(CompletionRequest(model, ...))`. It returns a `Completion` with the reply as `message` and the recorded `call`.
- A `CompletionRequest`'s `tools` are `ToolDefinition`s: pass the Tools you received, or anything with a `name`, `description` and `input_schema`.
- The runner records the call's tokens and cost and applies `max_model_calls`. Calls made another way are not supported.
- Run the tool calls yourself. Return a failed call, or a call to a Tool that wasn't offered, as a tool result with `is_error=True`: an error you don't catch fails the Turn. An error that isn't one of this package's is wrapped as `AgentFailedError`, so you don't need to wrap it.
- Return at least one Message: a Turn without any counts as failed, so returning none is an error.
- Return only what was said, not the verdict of a check, router or grader: it would be read as part of the answer.
- Keep the `id` of each reply you return, also if you convert it: it links the reply to its model call, which `context_size` needs.
- Return only the new Messages, and keep nothing between runs: the SessionStore is the only source of the conversation ([why](adr/0001-neutral-history-stateless-adapters.md)).

## Tool

Implement `description`, `input_schema` and `_call`. Example: `ShoutTool`.

- A Tool has a `name`, which a model calls it by ([its rule](usage.md#settings-worth-knowing)).
- Validate the arguments in `_call`: a model can send anything. A Pydantic model can give both the `input_schema` and the check, as `ShoutTool` does.
- Raise `ToolFailedError` when the call fails. The model sees its message, so put no secrets in it.
- Don't override `call`: it applies the Tool's limits.
- Don't name a property of the `input_schema` `config`, `run_manager` or `self`: LangChain keeps them, so a LangChain or LangGraph Agent's Tool would not get the value.

## SessionStore

Implement every method. Example: `DictSessionStore`.

- Raise `SessionNotFoundError` for a Session that doesn't exist.
- Store a Session's `Conversation` whole: its `compaction` and its Turns, each with its `model_calls`. `add_turn` leaves the `compaction` as it is, and `set_conversation` replaces both.
- Raise `SessionBusyError` from `claim_session` if the Session is already claimed, and always release the claim, also of a Session that was deleted while claimed. If several processes share the storage, make the claim work across them.
- Finish each write before returning, even when the Turn is cancelled: the next Turn can start right after, and a cancelled Turn is written while it's being cancelled.

## Compactor

Implement `should_compact` and `compact`. Example: `KeepLastTurn`.

- Decide in `should_compact`, which runs before each Turn: `compact` runs only if it returns `True`.
- Read `conversation.context_size` as the tokens of the newest completed Turn that has a model's reply ([how it is counted](usage.md#compaction)). It's `None` until a kept Turn has one. After a compaction it's the size from before, until the next such Turn.
- Make the calls of `compact` with `await completion_runner.arun(...)` on the `completion_runner` it receives, with the `model` it receives: the Compactor's own `model`, or the Turn's Model if that isn't set, with only the Compactor's `model_params` added: not those of the Agent or the Turn.
- Return the `Conversation` that replaces the Session's. Put what stands in for removed Turns in its `compaction`, a `Compaction`: an optional `summary` message for the model, and the `spend` of what you removed.
- Read the past from `conversation.context`, which starts with the summary of an earlier compaction. `conversation.messages` leaves it out, so a summary built from it loses what was compacted before.
- Don't make Turns: a Turn is only what a user sent and an Agent answered.
- The new Conversation's `spend` must include the old one's, or the Session's total spend shrinks.
