# Conventions

Rules for changing the code. For the main parts and how they work together, see the [architecture](architecture.md).

## Names

- Give an object a plain name: `agent`, `model`, `session_store`. A dict of objects gets a plain name too, not `x_by_key`: `models`, `tools`.
- An object holds the objects it uses, not their names: `agent.model`, `agent.tools`. Names stay in stored data and in logs, where a string that refers to an object ends in `_name` and a list of them in `_names`: `agent_name`, `offered_tool_names`. Any other identifier ends in `_id`: `session_id`, `tool_call_id`.
- A message object is named after its role: `user_message`, `response_messages`. An error's text is `error_message`, and an exception object is `error`.
- A value with a unit names it: `input_tokens`, `max_result_chars`, `usd`. `timeout` is in seconds, and `context_window` and `context_size` are in tokens.
- A limit on a count starts with `max_`: `max_model_calls`, `max_result_chars`.
- A value whose role matters says it: `requested_litellm_id` was asked for, `offered_tool_names` were made available, and `responded_model_id` is the model that responded. A `litellm_id` has the provider (`openai/gpt-6-luna`); a `model_id` does not (`gpt-6-luna`). In a record of calls, where nothing else is requested, plain `model_id` is enough.
- A boolean field starts with `is_`: `is_error`.
- Only fields passed to LiteLLM start with `litellm_`. Model arguments set by an Agent or a Compactor are `model_params`.
- When a method has a sync and an async version, the async one has an `a` in front: `run` and `arun` of the `CompletionRunner`.
- A built-in plugin class is named for what it is, followed by its base class: `LangGraphAgent`, `LangChainAgent`, `PythonTool`, `SummarizeCompactor`, `InMemorySessionStore`.
- An exception ends in `Error`, and one for a failed action is `<Thing>FailedError`: `ToolFailedError`.
- In text, capitalize the names of the library's objects: a Session, a Turn, the Model.

## Code

- The package's Pydantic models extend `StrictModel`. Don't change their lists or dicts: freezing doesn't protect them. `LangChainModel` and `LangChainTool` also extend LangChain's `BaseChatModel` and `StructuredTool`, which set their own fields, so they are the exceptions that aren't frozen.
- A fact lives on the object that owns it. Add a field only when something needs it.
- A field that can be `None` defaults to `None` (except `Spend.cost_usd`, which defaults to `0.0`), and a list or dict that may be left out defaults to empty. A setting has no other default, so every other setting is required.
- Number and boolean fields are strict, and decimal numbers reject infinity and NaN (`allow_inf_nan=False`). `tests/test_model_fields.py` checks this.
- Mark every method that overrides another with `@override`.
- When a base class's public method does shared work, such as applying limits, it calls a private abstract method that plugins implement: `Agent.run` calls `_run`, and `Tool.call` calls `_call`. Otherwise plugins implement the public method itself.
- A built-in plugin follows the [plugin rules](plugins.md). Its module is named after what it is, such as `tools/python.py` for `PythonTool`.
- An agent framework's library is an optional extra in `pyproject.toml`, imported only by its Agent plugin and the modules next to it: `agents/langgraph.py` for LangGraph, `agents/langchain.py` for LangChain, and `agents/langchain_adapter/` for the LangChain parts that LangChain-based Agents share. LiteLLM is imported only by `model/`, which alone knows its formats.
- `import buckwheat` loads neither LiteLLM nor any agent framework.
- No module outside a plugin family's folder imports a built-in plugin.
- The library reads no environment variables and changes no other library's settings.
- The public API is `buckwheat.__all__`. Adding a name is a promise to keep it.

## Docstrings

- Use Google style: a one-line summary, then `Args`, `Returns` or `Yields`, and `Raises`, one line per entry. No other text.
- Write a class's summary as a noun phrase, such as `The storage of Sessions.` or `What shortens …`.
- Say only what the thing is or does, in simple words. Don't describe other code. Details for users go in `docs/`.
- Use the same words for the same thing, such as `The id of the Session.`
- End a value's description, where needed, with `; None if …`, `; … if not set` (a setting) or `; … if omitted` (an argument).
- Start a module's docstring with what the module holds, and a function's with a verb that matches its name: `get_…` gets, `list_…` lists.
- Write a Pydantic field's docstring below the field, and the same for a type alias or constant in `__all__`.
- Write a property's docstring as a noun phrase for its value, with no `Returns`.
- Give every public method of a public class its own docstring.
- Give private helpers no docstring; use a `#` comment for a reason. A private abstract method that plugin authors implement, such as `_run`, has one, ending with `@public`, so that the API reference shows it.
- `scripts/build_api_docs.py` shows the real field types and defaults in the API reference. After upgrading pdoc or Pydantic, run `make docs`.

## Errors

- A message is a short phrase with a capital and no period, in one of these shapes:
  - `Cannot <verb> <thing>`, with at most one reason after a colon
  - `<Thing> '<name>' <problem>`
  - `Unknown <thing> '<name>'`, or `<Thing> '<id>' not found` for a stored record
  - `Missing 'key'` or `Invalid 'key': <reason>` for a setting
- Write a new message in a `msg` variable, then `raise SomeError(msg)`.
- Show the package's own names and enforced numbers (`..., the limit is N`). A message about a limit gives the number with its unit and names the setting that holds it, such as `timed out after 30.0 seconds ('timeout')`. A message about a wrong result says what came back, by type name, such as `it returned dict, not a list of Messages`. Never show the caller's data, such as message text or arguments.
- Put no secrets in error messages: they can reach the model, the caller and the logs.
- Always raise a wrapping error `from error`, and write only its message: never copy the cause's text or write `Caused by`. An error of a run shows no cause, so a secret in a foreign message can't reach the model, the caller or a log's message; the cause is in `__cause__` and the log's traceback.
- A wrong setting or a wrong call raises plain `ValueError`: a blank prompt, a Tool listed twice in a Turn, a function that can't be a Tool. Pydantic turns one raised while an object is created into a `ValidationError`, which is a `ValueError` too. A Tool a run is given that its Agent cannot use fails the Turn, as `AgentFailedError`.
- Wrong tool arguments show Pydantic's message, with input values hidden.
- Hide parameter dicts from `repr` with `repr=False`.

## Logging

- Use the standard `logging` module only, with no handler other than the package's `NullHandler`.
- Log inline, never through a helper function.
- A finished action is logged as `<action>_finished`, with a `status` as described in [Logging](usage.md#logging). Events during a Turn add `**get_log_fields()`.
- Fields hold names and numbers, never chat text, instructions or tool data. A new event needs a test for this.
- A failure is logged with `exc_info`, which includes the full traceback. Don't mask it: [logs are private](usage.md#safety).
- Field names must not clash with `LogRecord` attributes.

## Tracing

- Make a span with `start_as_current_span` of `tracing.py`, and write an action's log while its span is current.
- Spans hold what log fields may hold, and never an error's message. A new attribute needs a test.
- Use OpenTelemetry's name where one exists (`gen_ai.*` from its GenAI conventions, `error.type`), else `buckwheat.*`.

## Behavior to keep

- A request's own `model` and `messages` always win over model parameters of the same name.
- Record a call's spend before reading the response's message, so that a bad response still counts.
- The request built in `model/litellm_request.py` joins consecutive user messages, and consecutive assistant messages, because some providers reject them; tool results stay apart. The SessionStore keeps them separate.
- `SummarizeCompactor` wraps the old conversation in tags and then asks for a summary; without this, a model may continue the conversation instead.
- `LangChainModel`, the chat model that LangChain-based Agents give their graph, finds the runner and instructions of the Turn in a context variable (`TurnCompletionContext`), not in LangChain's run config, which belongs to the graph's code. So one object can serve many Turns at once. It ignores LangChain's global cache, so that every call reaches the Model and is counted.

## Tests

- `make check` runs offline. Keep its test coverage at 100%. `make live` makes real calls.
- Test behavior through the public interfaces. Fake only what is outside the package: plugins and the network.
- Give each test file a module docstring that says what it tests.
- Reuse `tests/fakes.py` and the `*_support.py` files. Test files don't import each other; shared fixtures are in `conftest.py`, which must not load LiteLLM.
- Use end-to-end tests with `ScriptedProvider` for loops, retries, timeouts and concurrency.
- Tests pass alone, in any order and in parallel. Wait for events, not fixed times.
- Live tests check behavior that is reliable, not exact wording.
- Keep the examples working: tests run every folder in `examples/`.
- When you add a test that guards against a bug, break the code once to see it fail.

## Documentation

- Keep the docs minimal: write only what readers can't easily guess and would get wrong. Say it once and link to it.
- `usage.md` explains how to use the library and its settings, `plugins.md` how to write plugins, and `architecture.md` is a short map.
- `make docs` builds the API reference from the docstrings; `docs.yml` publishes it when `main` is pushed.
- `publish.yml` uploads a release to PyPI when its tag, such as `v0.1.1`, is pushed. Set the version in `pyproject.toml` and `CHANGELOG.md` first.
- Add a decision record in `docs/adr/` only for a surprising, hard-to-reverse trade-off. Once a record is committed, don't rewrite it: write a new one that replaces it.
- A change that users can see updates the docs and `[Unreleased]` in `CHANGELOG.md` ([Keep a Changelog](https://keepachangelog.com/en/2.0.0/)). Versions cover the public API, the log events and the spans; mark breaking changes with `**Breaking:**`.
