# Usage

How to use the library once it's set up. To set it up, follow the [quick start](../README.md#quick-start).

## Conversations

- `await manager.create_session("simple_agent")` creates a Session with the Agent of that name. A Session keeps its Agent for its whole life.
- `await manager.get_session(session_id)` gets an existing Session. A Session's id is `session.session_id`.
- `await session.send_turn(text)` sends a message and returns a `Turn`. Its `response_messages` hold the reply; the last one's `text` is the answer.
- To use another Model or other Tools for one Turn, pass `requested_model_name` or `offered_tool_names` to `send_turn`. Any configured Model or Tool works; an empty list means no Tools.
- `await session.history()` returns the Messages of the conversation, without failed Turns.

## Tokens and cost

- Each `Turn` has `usage` (input and output tokens) and `cost`. Its `spend` holds both per answering model, such as `gpt-4o-mini-2024-07-18`.
- `await session.usage()` and `await session.cost()` add up all the Session's Turns, including failed ones.
- `cost.usd` is LiteLLM's estimate in US dollars, or `None` if any of the calls couldn't be priced.

## Errors

Loading the configuration and holding conversations can raise these errors. All of them are subclasses of `AgentError`.

| Error | Meaning |
|---|---|
| `ConfigError` | The configuration file can't be read or is invalid, or a plugin's startup check failed. |
| `NotAllowedError` | An Agent, Model or Tool name is unknown, or the message is blank or longer than `max_user_message_chars`. |
| `SessionNotFoundError` | The Session doesn't exist. |
| `SessionBusyError` | The Session is already running a Turn. |
| `TurnFailedError` | A Turn failed after it started. The error that caused it is in `__cause__`. |

- A Turn also fails if a model's reply is empty, cut off or withheld, or if the Agent goes over `max_model_calls`.
- A failed or cancelled Turn is still stored, without a reply. A cancelled one then raises `asyncio.CancelledError` again.
- **Tools aren't undone.** If a Turn fails after a Tool ran, sending the message again can repeat the Tool's action.
- The `TurnFailedError` message shows only the type of a `ConfigError` or of an error from outside the library, not its text.

## Writing a LangGraph Agent

The Agent's `entrypoint` names a function that builds the graph: `build_graph(llm)` or `build_graph(llm, tools)`. `llm` is a LangChain chat model that calls the Turn's Model, and `tools` is a list of LangChain tools for the Turn's Tools. The function returns a compiled graph whose state has a `messages` list. See [the example](../examples/quick_start/simple_agent.py).

- Name the parameter `tools` to receive the Tools.
- Make model calls through `llm`: only those calls are counted in tokens and cost, and limited by `max_model_calls`.
- Don't cache the graph, `llm` or `tools`: they belong to one Turn.
- When called, `llm` accepts only `stop`, and it can bind only the Turn's Tools. Other model settings belong in the Agent's `model_params`.
- When a Tool raises `ToolFailedError` (a failing `python` Tool always raises it), the Turn goes on: the model gets the error message as the Tool's result. Any other error fails the Turn, unless the graph catches it.
- Of the messages the graph adds, the reply keeps the tool calls, the tool results and the last AI message.

## Compaction

- **Compaction permanently replaces older Turns.** With `summarize`, their messages, tool results and per-Turn tokens and cost are lost; the Session's totals are kept. If you need the original messages, store them yourself. [Why](adr/0004-compaction-replaces-turns.md).
- After a `summarize` compaction, `session.history()` starts with the summary: a user message wrapped in `<conversation_summary>` tags.
- Compaction can't prevent every context overflow, for example when a single message or Turn is too long.
- If compaction fails, the Turn fails and the earlier Turns stay as they were.

## Logging

The library logs through Python's `logging` module, under the `buckwheat` logger. Nothing is printed until you add a handler. Add it before `build_session_manager` to also see the `startup` event.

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
| `startup` | `build_session_manager` has built the SessionManager |
| `session_created` | A Session was created |
| `turn_finished` | A Turn ended |
| `compaction_finished` | A compaction ended |
| `model_call_finished` | A model call ended |
| `tool_call_finished` | A tool call ended |

- Each `_finished` event has a `status`: `completed`, `failed` or `cancelled`.
- `INFO` shows startup, Sessions, Turns and compactions. `DEBUG` adds model and tool calls that didn't fail. Failures are `WARNING` and include the traceback.
- Events during a Turn also have `session_id`, `turn_id` and `agent_name`.

## Safety

- **Keep logs, error causes and tracebacks private.** They can contain secrets or personal data.
- **Put no secrets in `ToolFailedError` messages.** When a `python` Tool's function raises any other error, the model sees only its type.

## Known limits

- Only LangGraph Agents are built in. Real calls have been tested only with OpenAI.
- The built-in Memory loses all Sessions when the process stops.
- The reply arrives only when the Turn ends; it isn't streamed.
- Nothing limits a whole Turn's time, tokens or cost. To limit time, wrap `send_turn` in `asyncio.timeout`.
- A tool call with unreadable arguments fails the Turn.
