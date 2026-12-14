# Usage

How to use the library once it's set up. To set it up, follow the [quick start](../README.md#quick-start).

## Conversations

- `await harness.create_session()` creates a Session, and `await harness.get_session(session_id)` gets an existing one. A Session's id is `session.id`. `await harness.delete_session(session_id)` deletes it with its conversation, and raises `SessionBusyError` while it is running a Turn.
- `await session.run_turn(agent, prompt)` runs one Turn with the Agent, and returns a `Turn`. Its `response_messages` hold the reply; the last one's `text` is the answer.
- A Session doesn't have an Agent: you say which one runs each Turn. Each Turn records the Agent's name in `turn.agent_name`, and nothing stops you from using another Agent in the same Session.
- To use another Model or other Tools for one Turn, pass a `Model` as `model` or a list of `Tool`s as `tools` to `run_turn`. An empty list means no Tools. To change model settings for one Turn, pass `model_params`, such as `model_params={"temperature": 0}`: they override the Model's and the Agent's settings, only for the keys you name.
- `await session.get_messages()` returns what was said: the Messages of the Turns, without failed ones. After a compaction, only the kept and later Turns are there.

## Setting up in code

Create the objects: an Agent holds its `Model` and `Tools`, the `Harness` takes a SessionStore, and `run_turn` takes the Agent. The library reads no configuration file: keep your own settings wherever you like and build the objects from them ([why](adr/0007-no-configuration-in-the-library.md)). A plugin checks its settings when you create it, and a wrong one raises Pydantic's `ValidationError`. The [quick start](../examples/quick_start/main.py) builds its Agent this way.

```python
from buckwheat import Harness, Model
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool

agent = LangGraphAgent(
    name="simple_agent",
    instructions="You are a helpful assistant.",
    model=Model(litellm_id="openai/gpt-4o-mini"),
    tools=[PythonTool(function=current_time)],
    entrypoint=build_graph,
)
harness = Harness(InMemorySessionStore())
session = await harness.create_session()
```

`current_time` and `build_graph` are in the quick start's [`tool.py`](../examples/quick_start/tool.py) and [`agent.py`](../examples/quick_start/agent.py).

## Settings worth knowing

- **API keys** go in environment variables, such as `OPENAI_API_KEY`, set before the process starts. [LiteLLM's provider pages](https://docs.litellm.ai/docs/providers) list each provider's variables and model ids. The library doesn't load `.env` files, but LiteLLM may; set `LITELLM_MODE=PRODUCTION` to stop it.
- **`Model.litellm_params`** go to LiteLLM unchecked, for example `timeout` or `api_base`. The `model_params` of an Agent, of a Turn and of a Compactor override them, key by key. Put settings that belong to one provider, such as `api_base`, in `litellm_params`, not in an Agent's `model_params`, which also apply to a Model given to `run_turn`.
- Set a `timeout` in `litellm_params`: LiteLLM's default is 600 seconds.
- For custom prices, set both `input_cost_per_token` and `output_cost_per_token` in `litellm_params`. They aren't validated, and Models with the same `litellm_id` share them.
- **`context_window`** is the most input tokens a Model accepts; LiteLLM's figure is used if it isn't set. `SummarizeCompactor` needs the window of every Model that runs Turns, so set it if LiteLLM doesn't know it.
- **`max_model_calls`**: set it when the Agent has Tools, because a model may keep retrying a failing Tool. A Compactor's calls don't count. It counts the calls that got a response, so calls made at the same time can go over it by a few.
- **`timeout` and `max_result_chars`** of a Tool limit one call's seconds and the characters kept from a result. A longer result is cut, and a line at its end says so. After a timeout, a sync function keeps running in the background.
- **`threshold`** of a `SummarizeCompactor` compares the [size of the context](#compaction) with the context window of the next Turn's Model. It also waits until there are more completed Turns than `keep_recent_turns`.

A `PythonTool` function can be sync or `async`, and needs:

- to be a function or method, not a class or another callable object
- only parameters that can be passed by name: no `*args`, `**kwargs` or positional-only ones
- a docstring, whose first paragraph the model sees
- JSON-compatible type hints on all parameters (`Annotated[str, Field(description="...")]` adds a description)
- no parameter names that start with `_` or that Pydantic models use (such as `schema` or `json`), and none of `config`, `run_manager`, `runtime` and `self`, which LangChain or LangGraph may keep for themselves

A result that isn't a string is sent to the model as JSON. Its name is the function's name unless you set `name`.

## Tokens and cost

- A `Turn`'s `spend` has `input_tokens`, `output_tokens`, `reasoning_tokens` and `cost_usd`. Its `model_calls` show the same per call, with the model that responded, without the provider, such as `gpt-4o-mini-2024-07-18`.
- `output_tokens` is what the model wrote, without `reasoning_tokens`, what it used to think first. Providers bill both, so add them to compare with a bill.
- `await session.get_spend()` adds up all the Session's Turns, including failed and compacted ones.
- `cost_usd` is LiteLLM's estimate in US dollars, or `None` if any of the calls couldn't be priced.

## Errors

Running and holding conversations can raise these errors. All of them are subclasses of `AgentError`.

| Error | Meaning |
|---|---|
| `SessionNotFoundError` | The Session doesn't exist. |
| `SessionBusyError` | The Session is already running a Turn. |
| `TurnFailedError` | A Turn failed after it started. Its message is `Cannot run turn`. The error that failed it is in `__cause__`; follow the chain to the root, for example a provider's error under an `AgentFailedError`. The log has the whole traceback. |

- `TurnFailedError` is raised from the error that failed the Turn, such as `ModelFailedError` (the `max_model_calls` limit was reached, or a response was unusable: empty, cut off, withheld, or with tool-call arguments that are not a JSON object), `CompactorFailedError`, `AgentFailedError` or `ToolFailedError`.
- A failed or cancelled Turn is stored only if a model replied during it, for what it spent: with `is_failed` true, without `response_messages` and without the error, which you get from the raised exception and the log. A cancelled one raises `asyncio.CancelledError` again. If storing it fails too, you still get the Turn's error, and the store's error is in the log.
- **Tools aren't undone.** If a Turn fails after a Tool ran, sending the message again can repeat the Tool's action.
- A blank message, or a Tool listed twice in a Turn, raises `ValueError`.
- Errors of your SessionStore reach you unchanged, not as `TurnFailedError`.
- An error's message never repeats its cause, so a secret in a provider's text can't reach the model or a log's message.

## Writing a LangGraph Agent

The Agent's `entrypoint` is the function that builds the graph: `build_graph(llm)` or `build_graph(llm, tools)`. `llm` is a LangChain chat model that calls the Turn's Model, and `tools` is a list of LangChain tools for the Turn's Tools. The function returns a compiled graph whose state has a `messages` list. See [the example](../examples/quick_start/agent.py).

- Name the parameter `tools` to receive the Tools.
- Make model calls through `llm`: only those calls are counted in tokens and cost, and limited by `max_model_calls`.
- Don't cache the graph, `llm` or `tools`: they belong to one Turn.
- When called, `llm` accepts only `stop`, and it can bind only the Turn's Tools, so `with_structured_output` doesn't work. Other model settings belong in the Agent's `model_params`.
- Some providers refuse a request that ends with an AI message. If a node adds a reply and the model is called again, add your next instruction to that call as a `HumanMessage`.
- When a Tool raises `ToolFailedError` (a failing `PythonTool` always raises it), the Turn goes on: the model gets the error message as the Tool's result. Any other error fails the Turn, unless the graph catches it.
- The response is every AI and tool message the graph adds, and later Turns send all of it to the model. So add only what is said: a check, router or grader keeps its decision in the graph's state, not in `messages`. User and system messages that the graph adds are not part of the response.

## Compaction

- **An Agent holds its Compactor.** Pass `compactor=` when you create the Agent.
- **Compaction permanently replaces older Turns.** With a `SummarizeCompactor`, a short record takes their place: their messages, tool results and per-Turn tokens and cost are lost, and the Session's totals are kept. If you need the original messages, store them yourself. [Why](adr/0004-compaction-replaces-turns.md).
- After a `SummarizeCompactor` compaction, the model gets the summary first: a user message wrapped in `<conversation_summary>` tags. `session.get_messages()` doesn't include it.
- The size of the context comes from the model's latest replies in a Turn with no tool result between them: the input tokens of the call that wrote the first, plus the output tokens of the calls that wrote them all. In most graphs that is one call. A message your code writes isn't counted until a model reply reads it, and a Turn with no reply from a model, such as a fixed refusal, leaves the size as it was.
- Send the model all the messages and leave shortening to compaction. If your graph trims or summarizes them itself, the size is that of the shortened request, so compaction may never run while the stored conversation keeps growing.
- Compaction can't prevent every context overflow, for example when a single message or Turn is too long.
- If compaction fails, the Turn fails and the earlier Turns stay as they were.

## Logging

The library logs through Python's `logging` module, under the `buckwheat` logger. It sets up no handler and no format: you choose both. Each event is a log record whose message is the event name, and its fields are attributes of the record, such as `record.status`. Use a formatter that writes them, such as [python-json-logger](https://github.com/nhairs/python-json-logger), which adds them to its JSON.

```python
import logging

from pythonjsonlogger.json import JsonFormatter

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logger = logging.getLogger("buckwheat")
logger.addHandler(handler)
logger.setLevel("INFO")
logging.getLogger("LiteLLM").setLevel("WARNING")  # LiteLLM's DEBUG logs contain chat text
```

| Event | Logged when | Its fields |
|---|---|---|
| `session_created` | A Session was created | `session_id` |
| `session_deleted` | A Session was deleted | `session_id` |
| `turn_finished` | A Turn ran and ended, stored or not | `status`, `duration_ms`, `requested_litellm_id`, `offered_tool_names`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd` |
| `turn_save_finished` | A Turn was stored | `status`, `duration_ms` |
| `compaction_finished` | A compaction ended | `status`, `duration_ms`, and when it completed, `turns_before`, `turns_after` |
| `model_call_finished` | A model call ended | `status`, `duration_ms`, `requested_litellm_id`, and when a response came, `responded_model_id`, `finish_reason`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `cost_usd` |
| `tool_call_finished` | A tool call ended | `status`, `duration_ms`, `tool_name` |

- Each `_finished` event has a `status`: `completed`, `failed` or `cancelled`. `duration_ms` is in whole milliseconds, and `cost_usd` is `None` if a call couldn't be priced.
- Events during a Turn also have `session_id`, `turn_id` and `agent_name`.

| Status | Level |
|---|---|
| `completed` | `INFO` for Sessions, Turns and compactions; `DEBUG` for model calls, tool calls and stored Turns |
| `failed` | `WARNING`, with the traceback |
| `cancelled` | `INFO` for Turns, compactions and stored Turns; `DEBUG` for model and tool calls; no traceback, because a cancel is not a failure |

## Safety

- **Keep logs, error causes and tracebacks private.** They can contain secrets or personal data.
- **Put no secrets in `ToolFailedError` messages.** When a `PythonTool`'s function raises any other error, the model sees only `Cannot run tool`.

## Known limits

- Only LangGraph Agents are built in. Real calls have been tested only with OpenAI.
- The built-in SessionStore loses all Sessions when the process stops.
- The reply arrives only when the Turn ends; it isn't streamed.
- Nothing limits a whole Turn's time, tokens or cost. To limit time, wrap `run_turn` in `asyncio.timeout`.
