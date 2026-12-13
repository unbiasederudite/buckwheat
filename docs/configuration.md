# Configuration

The configuration is a JSON file that describes your Models, Tools, Agents, SessionStore and optional Compactors. Load it with `load_config("config.json")`, or use `Config.model_validate(values)` for a dictionary, and pass the result to `build_harness`.

- **Load only trusted configurations:** they name code that is imported and run.
- Put provider API keys in environment variables, such as `OPENAI_API_KEY`, not in the configuration. [LiteLLM's provider pages](https://docs.litellm.ai/docs/providers) list each provider's variables and model ids. The library doesn't load `.env` files, but LiteLLM may; set `LITELLM_MODE=PRODUCTION` to stop it.
- Unknown keys are rejected. An invalid dictionary raises Pydantic's `ValidationError` instead of a [`ConfigError`](usage.md#errors).
- `build_harness` checks the plugins' settings, such as code paths. It doesn't check API keys, model ids or context windows: those fail at the first Turn that needs them.

## Example

The quick start's [`config.json`](../examples/quick_start/config.json) uses every section: `models`, `tools`, `agents` and `session_store`, and the `compactor` of an Agent.

## Top level

In the tables below, **required** means you must set the key. **not set** means you can leave it out.

| Key | Value | Default | Description |
|---|---|---|---|
| `session_store` | object | required | Where Sessions are stored. |
| `models` | object | required | The Models, each under a name you choose. |
| `tools` | object | `{}` | The Tools, each under a name you choose. |
| `agents` | object | required | The Agents, each under a name you choose. |

You choose the names under `models`, `tools` and `agents`. Settings such as `model` and `tools` refer to them, and an unknown name is rejected when the configuration loads. A Tool and an Agent are named by their key, so their entries have no `name`.

## Models

| Key | Value | Default | Description |
|---|---|---|---|
| `litellm_id` | string | required | The LiteLLM model id, such as `openai/gpt-4o-mini`. |
| `litellm_params` | object | `{}` | Extra arguments for every LiteLLM call, such as timeouts or prices. |
| `context_window` | integer, above 0 | not set | The most input tokens the Model accepts; LiteLLM's figure if not set. |

- `litellm_params` go to LiteLLM unchecked, for example `timeout` or `api_base`. An Agent's or Compactor's `model_params` override them.
- `summarize` compaction needs the context window of every Model that runs Turns: set `context_window` on it if LiteLLM doesn't know it.
- Set a `timeout` in `litellm_params`: LiteLLM's default is 600 seconds.
- For custom prices, set both `input_cost_per_token` and `output_cost_per_token` in `litellm_params`. They aren't validated, and Models with the same `litellm_id` share them.

## Agents

| Key | Value | Default | Description |
|---|---|---|---|
| `type` | `"langgraph"` | required | The plugin to use. |
| `instructions` | string | required | What the Agent is told to do. |
| `model` | string | required | The name of the Agent's default Model. |
| `model_params` | object | `{}` | Extra arguments for the Agent's model calls, such as `temperature`. |
| `tools` | list of strings | `[]` | The names of the Agent's default Tools. |
| `max_model_calls` | integer, above 0 | not set | The most model calls in one Turn; no limit if not set. |
| `compactor` | object | not set | How the Agent's Session histories are shortened, set as [below](#compaction); never if not set. |
| `entrypoint` | string | required | The function that builds the graph, as `module:function`. |

- Set `max_model_calls` when the Agent has Tools: a model may keep retrying a failing Tool. A Compactor's calls don't count. It counts the calls that got a response, so calls made at the same time can go over it by a few.
- See [how to write the `entrypoint` function](usage.md#writing-a-langgraph-agent).

## Tools

| Key | Value | Default | Description |
|---|---|---|---|
| `type` | `"python"` | required | The plugin to use. |
| `timeout` | number, above 0 | not set | The most seconds one call may take; no limit if not set. |
| `max_result_chars` | integer, above 0 | not set | The most characters kept from a result; no limit if not set. |
| `function` | string | required | The Python function, as `module:function`. |

A model calls the Tool by its name, which is its key.

A result longer than `max_result_chars` is cut, and a line at its end says so. After a `timeout`, a sync function keeps running in the background.

A `python` function can be sync or `async` and needs:

- to be a function or method, not a class or another callable object
- only parameters that can be passed by name: no `*args`, `**kwargs` or positional-only ones
- a docstring, whose first paragraph the model sees
- JSON-compatible type hints on all parameters (`Annotated[str, Field(description="...")]` adds a description)
- no parameter names that start with `_` or that Pydantic models use (such as `schema` or `json`), and none of `config`, `run_manager`, `runtime` and `self`, which LangChain or LangGraph may keep for themselves

A result that isn't a string is sent to the model as JSON.

## Compaction

The `compactor` of an Agent. Each Agent has its own; an Agent without one never shortens its conversation.

| Key | Value | Default | Description |
|---|---|---|---|
| `type` | `"summarize"` | required | The plugin to use. |
| `model` | string | the Turn's Model | The name of the Model that writes the summary. |
| `model_params` | object | `{}` | Extra arguments for the Compactor's model calls, such as `temperature`. |
| `instructions` | string | required | What the Model is told to do when it writes the summary. |
| `threshold` | number, above 0, at most 1 | required | The filled share of the context window at which compaction starts. |
| `keep_recent_turns` | integer, above 0 | required | The number of latest completed Turns to keep unchanged. |

- `threshold` compares the [size of the context](usage.md#compaction) with the context window of the next Turn's Model.
- Compaction also waits until there are more completed Turns than `keep_recent_turns`.
- See [what compaction changes in a conversation](usage.md#compaction).

## SessionStore

| Key | Value | Default | Description |
|---|---|---|---|
| `type` | `"in_memory"` | required | The plugin to use. |

## Your own plugins

A [plugin of your own](plugins.md) has the settings of its base class, listed in the [API reference](https://unbiasederudite.github.io/buckwheat/), plus its own.
