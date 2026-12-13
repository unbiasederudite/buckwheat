# Usage

How to use the library once it's set up. To set it up, follow the [quick start](../README.md#quick-start).

## Conversations

- `await harness.create_session()` creates a Session, and `await harness.get_session(session_id)` gets an existing one. A Session's id is `session.id`. `await harness.delete_session(session_id)` deletes it with its conversation, and raises `SessionBusyError` while it is running a Turn.
- `await session.run_turn(agent, prompt)` runs one Turn with the Agent, such as `config.agents["simple_agent"]`, and returns a `Turn`. Its `response_messages` hold the reply; the last one's `text` is the answer.
- A Session doesn't have an Agent: you say which one runs each Turn. Each Turn records the Agent's name in `turn.agent_name`, and nothing stops you from using another Agent in the same Session.
- To use another Model or other Tools for one Turn, pass a `Model` as `model` or a list of `Tool`s as `tools` to `run_turn`. An empty list means no Tools.
- `await session.get_messages()` returns what was said: the Messages of the Turns, without failed ones. After a compaction, only the kept and later Turns are there.

## Setting up in code

A configuration file is optional. Build the objects and pass them to a `Harness`; each Agent holds its `Model` and `Tools`, and the Harness checks the plugins' settings when you create it.

```python
from buckwheat import Harness, Model
from buckwheat.agents.langgraph import LangGraphAgent
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool

agent = LangGraphAgent(
    name="simple_agent",
    instructions="You are a helpful assistant.",
    model=Model(litellm_id="openai/gpt-4o-mini"),
    tools=[PythonTool(function=current_time)],  # a function, or "module:function"
    entrypoint=build_graph,  # a function, or "module:function"
)
harness = Harness([agent], InMemorySessionStore())
session = await harness.create_session()
```

## Tokens and cost

- A `Turn`'s `spend` has `input_tokens`, `output_tokens`, `reasoning_tokens` and `cost_usd`. Its `model_calls` show the same per call, with the model that responded, without the provider, such as `gpt-4o-mini-2024-07-18`.
- `output_tokens` is what the model wrote, without `reasoning_tokens`, what it used to think first. Providers bill both, so add them to compare with a bill.
- `await session.get_spend()` adds up all the Session's Turns, including failed and compacted ones.
- `cost_usd` is LiteLLM's estimate in US dollars, or `None` if any of the calls couldn't be priced.

## Errors

Loading the configuration and holding conversations can raise these errors. All of them are subclasses of `AgentError`.

| Error | Meaning |
|---|---|
| `ConfigError` | The configuration file can't be read or is invalid, two Agents have the same name, or a plugin's startup check failed. |
| `NotAllowedError` | A Tool is listed twice, or the message is blank. |
| `SessionNotFoundError` | The Session doesn't exist. |
| `SessionBusyError` | The Session is already running a Turn. |
| `TurnFailedError` | A Turn failed after it started. The error that caused it is in `__cause__`. |

- A Turn also fails if a model's response is empty, cut off or withheld, or if the Agent goes over `max_model_calls`.
- A failed or cancelled Turn is stored only if a model replied during it, for what it spent: with `is_failed` true, without `response_messages` and without the error, which you get from the raised exception and the log. A cancelled one raises `asyncio.CancelledError` again.
- **Tools aren't undone.** If a Turn fails after a Tool ran, sending the message again can repeat the Tool's action.
- The `TurnFailedError` message shows only the type of a `ConfigError` or of an error from outside the library, not its text.

## Writing a LangGraph Agent

The Agent's `entrypoint` is the function that builds the graph, or its path: `build_graph(llm)` or `build_graph(llm, tools)`. `llm` is a LangChain chat model that calls the Turn's Model, and `tools` is a list of LangChain tools for the Turn's Tools. The function returns a compiled graph whose state has a `messages` list. See [the example](../examples/quick_start/simple_agent.py).

- Name the parameter `tools` to receive the Tools.
- Make model calls through `llm`: only those calls are counted in tokens and cost, and limited by `max_model_calls`.
- Don't cache the graph, `llm` or `tools`: they belong to one Turn.
- When called, `llm` accepts only `stop`, and it can bind only the Turn's Tools, so `with_structured_output` doesn't work. Other model settings belong in the Agent's `model_params`.
- Some providers refuse a request that ends with an AI message. If a node adds a reply and the model is called again, add your next instruction to that call as a `HumanMessage`.
- When a Tool raises `ToolFailedError` (a failing `python` Tool always raises it), the Turn goes on: the model gets the error message as the Tool's result. Any other error fails the Turn, unless the graph catches it.
- The response is every AI and tool message the graph adds, and later Turns send all of it to the model. So add only what is said: a check, router or grader keeps its decision in the graph's state, not in `messages`. User and system messages that the graph adds are not part of the response.

## Compaction

- **An Agent holds its Compactor.** Set it in the Agent's `compactor` entry, or pass `compactor=` when you create the Agent in code.
- **Compaction permanently replaces older Turns.** With `summarize`, a short record takes their place: their messages, tool results and per-Turn tokens and cost are lost, and the Session's totals are kept. If you need the original messages, store them yourself. [Why](adr/0004-compaction-replaces-turns.md).
- After a `summarize` compaction, the model gets the summary first: a user message wrapped in `<conversation_summary>` tags. `session.get_messages()` doesn't include it.
- The size of the context comes from the model's latest replies in a Turn with no tool result between them: the input tokens of the call that wrote the first, plus the output tokens of the calls that wrote them all. In most graphs that is one call. A message your code writes isn't counted until a model reply reads it, and a Turn with no reply from a model, such as a fixed refusal, leaves the size as it was.
- Send the model all the messages and leave shortening to compaction. If your graph trims or summarizes them itself, the size is that of the shortened request, so compaction may never run while the stored conversation keeps growing.
- Compaction can't prevent every context overflow, for example when a single message or Turn is too long.
- If compaction fails, the Turn fails and the earlier Turns stay as they were.

## Logging

The library logs through Python's `logging` module, under the `buckwheat` logger. Nothing is printed until you add a handler. Add it before `build_harness` to also see the `startup` event.

```python
import logging

from buckwheat import JsonFormatter

handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())  # or TextFormatter()
logger = logging.getLogger("buckwheat")
logger.addHandler(handler)
logger.setLevel("INFO")
logging.getLogger("LiteLLM").setLevel("WARNING")  # LiteLLM's DEBUG logs contain chat text
```

| Event | Logged when |
|---|---|
| `startup` | `build_harness` has built the Harness |
| `session_created` | A Session was created |
| `session_deleted` | A Session was deleted |
| `turn_finished` | A Turn ran and ended, stored or not |
| `turn_save_finished` | A Turn was stored |
| `compaction_finished` | A compaction ended |
| `model_call_finished` | A model call ended |
| `tool_call_finished` | A tool call ended |

- Each `_finished` event has a `status`: `completed`, `failed` or `cancelled`.
- `INFO` shows startup, Sessions, Turns and compactions. `DEBUG` adds model and tool calls that didn't fail, and Turns that were stored. Failures are `WARNING` and include the traceback.
- Events during a Turn also have `session_id`, `turn_id` and `agent_name`.

## Safety

- **Keep logs, error causes and tracebacks private.** They can contain secrets or personal data.
- **Put no secrets in `ToolFailedError` messages.** When a `python` Tool's function raises any other error, the model sees only its type.

## Known limits

- Only LangGraph Agents are built in. Real calls have been tested only with OpenAI.
- The built-in SessionStore loses all Sessions when the process stops.
- The reply arrives only when the Turn ends; it isn't streamed.
- Nothing limits a whole Turn's time, tokens or cost. To limit time, wrap `run_turn` in `asyncio.timeout`.
- A tool call with unreadable arguments fails the Turn.
