"""What several log test files share: the schema, a logged conversation, a failing one."""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import Serve, make_agent, make_compactor, make_model, wait_until
from fakes import (
    SUMMARY_INSTRUCTIONS,
    AgentSession,
    make_harness,
    make_session,
    python_tool,
    start_session,
)
from scripted_provider import Reply, ScriptedProvider, error_reply, text_reply, tool_reply
from tool_samples import sleeping

# What every log record has; the rest are the fields an event adds with `extra`.
STANDARD_ATTRIBUTES = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}

TURN_FIELDS = {"session_id", "turn_id", "agent_name"}

# The events made outside a Turn: they have no Turn fields (no turn_id, no agent_name).
OUTSIDE_A_TURN = {"session_created", "session_deleted"}

TURN_END_FIELDS = {
    "requested_litellm_id",
    "offered_tool_names",
    "status",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cost_usd",
}

# event, with " failed" or " cancelled" if that ending has other fields:
# (levels it may have, the fields it always has beside the ids)
SCHEMA: dict[str, tuple[set[str], set[str]]] = {
    "session_created": ({"info"}, {"session_id"}),
    "session_deleted": ({"info"}, {"session_id"}),
    "turn_finished": ({"info", "warning"}, TURN_END_FIELDS),
    "turn_finished cancelled": ({"info"}, TURN_END_FIELDS),
    "turn_save_finished": ({"debug", "info"}, {"status", "duration_ms"}),
    "turn_save_finished failed": ({"warning"}, {"status", "duration_ms"}),
    "model_call_finished": (
        {"debug"},
        {
            "status",
            "requested_litellm_id",
            "responded_model_id",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "cost_usd",
            "duration_ms",
            "finish_reason",
            "tool_call_names",
        },
    ),
    "model_call_finished failed": ({"warning"}, {"status", "requested_litellm_id", "duration_ms"}),
    "model_call_finished cancelled": (
        {"debug"},
        {"status", "requested_litellm_id", "duration_ms"},
    ),
    "tool_call_finished": ({"debug", "warning"}, {"status", "tool_name", "duration_ms"}),
    "tool_call_finished cancelled": ({"debug"}, {"status", "tool_name", "duration_ms"}),
    "compaction_finished": (
        {"info"},
        {
            "status",
            "turns_before",
            "turns_after",
            "duration_ms",
        },
    ),
    "compaction_finished failed": ({"warning"}, {"status", "duration_ms"}),
    "compaction_finished cancelled": ({"info"}, {"status", "duration_ms"}),
}


def ours(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Get the records of the package, not those of LiteLLM or any other library."""
    return [r for r in caplog.records if r.name.startswith("buckwheat.")]


def fields_of(record: logging.LogRecord) -> dict[str, Any]:
    """Get the fields an event added to its record with `extra`."""
    return {k: v for k, v in record.__dict__.items() if k not in STANDARD_ATTRIBUTES}


def kind(record: logging.LogRecord) -> str:
    """Get the key of the record in SCHEMA: its event, plus its status if that has one."""
    event = record.getMessage()
    ended = f"{event} {getattr(record, 'status', None)}"
    return ended if ended in SCHEMA else event


def error_text(record: logging.LogRecord) -> str:
    """Get the traceback of a record's error, as any formatter writes it; empty if it has none."""
    return logging.Formatter().formatException(record.exc_info) if record.exc_info else ""


def whole_text(record: logging.LogRecord) -> str:
    """Get everything a formatter could write of a record: all its attributes and its traceback."""
    return repr(record.__dict__) + logging.Formatter().format(record)


def without_errors(record: logging.LogRecord) -> str:
    """Get the record as text, minus its error (`exc_info` and `exc_text`)."""
    kept = {k: v for k, v in record.__dict__.items() if k not in {"exc_info", "exc_text"}}
    return repr(kept)


NUMBERS = {
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "turns_before",
    "turns_after",
}
LISTS = {"offered_tool_names", "tool_call_names"}
TEXTS = {
    "session_id",
    "turn_id",
    "agent_name",
    "tool_name",
    "requested_litellm_id",
    "responded_model_id",
    "status",
    "finish_reason",
}


def check_schema(record: logging.LogRecord, *, complete: bool = True) -> None:
    """Check a record of the package against SCHEMA, and that its fields are plain JSON values.

    A real provider may leave out a field, so a live test passes `complete=False`.
    """
    levels, fields = SCHEMA[kind(record)]
    in_turn = record.getMessage() not in OUTSIDE_A_TURN
    given = fields_of(record)
    expected = fields | (TURN_FIELDS if in_turn else set())
    assert set(given) <= expected, given
    assert not complete or expected <= set(given), given
    assert record.levelname.lower() in levels, record
    assert record.name.startswith("buckwheat."), record
    # an application that formats records as JSON needs no `default=` for any value
    assert json.loads(json.dumps(given)) == given, given
    for key, value in given.items():
        if key in NUMBERS:
            assert type(value) is int, (key, given)  # a bool would not do
        elif key in LISTS:
            assert isinstance(value, list), (key, given)
        elif key in TEXTS and value is not None:
            assert isinstance(value, str), (key, given)


# Text that is somebody's data: even at DEBUG it reaches a log line only inside an error's text.
USER, ARGUMENT, ANSWER = "MARKER-user", "MARKER-arg", "MARKER-answer"
SUMMARY, PROVIDER_ERROR, INSTRUCTIONS = (
    "MARKER-summary",
    "MARKER-provider-error",
    "MARKER-instructions",
)
TOOL_SECRET = "hunter2"  # noqa: S105  (what the leaks_secret test tool puts in its error)
EVERYTHING = [USER, ARGUMENT, ANSWER, SUMMARY, PROVIDER_ERROR, INSTRUCTIONS, TOOL_SECRET]


def respond(request: dict[str, Any]) -> Reply:
    messages = request["messages"]
    if messages[0]["content"] == SUMMARY_INSTRUCTIONS:
        return text_reply(SUMMARY, prompt_tokens=20, completion_tokens=5)
    last = messages[-1]
    if last["role"] == "tool":
        return text_reply(ANSWER, prompt_tokens=50, completion_tokens=3)
    text = last["content"]
    if "explode" in text:
        return error_reply(500, PROVIDER_ERROR)
    if "reveal" in text:
        return tool_reply(("c2", "leaks_secret", "{}"), prompt_tokens=10, completion_tokens=2)
    return tool_reply(
        ("c1", "repeat", json.dumps({"text": ARGUMENT, "times": 2})),
        prompt_tokens=10,
        completion_tokens=2,
    )


async def run_scenario(
    provider: ScriptedProvider, caplog: pytest.LogCaptureFixture
) -> list[logging.LogRecord]:
    model = make_model(provider, context_window=60)
    agent = make_agent(
        model,
        [python_tool("repeat"), python_tool("leaks_secret")],
        instructions=INSTRUCTIONS,
        compactor=make_compactor(model),
    )
    harness = make_harness()
    session = await start_session(harness, agent)

    await session.run_turn(f"{USER} please use the tool")
    await session.run_turn("reveal the secret")
    with pytest.raises(TurnFailedError):
        await session.run_turn("explode now")
    await harness.delete_session(session.id)

    return ours(caplog)


async def cancel_scenario(
    serve: Serve, caplog: pytest.LogCaptureFixture
) -> list[logging.LogRecord]:
    """Cancel a Turn while its summary is being made, then another while its tool sleeps."""
    sleeping.clear()
    summary_is_held = [True]

    def respond_and_hold(request: dict[str, Any]) -> Reply:
        messages = request["messages"]
        if messages[0]["content"] == SUMMARY_INSTRUCTIONS:
            return text_reply(SUMMARY, hold=summary_is_held[0])
        if "sleep" in messages[-1]["content"] and messages[-1]["role"] == "user":
            return tool_reply(("c1", "sleep_async", '{"seconds": 30}'), prompt_tokens=50)
        return text_reply("ok", prompt_tokens=50, completion_tokens=3)

    server = serve(respond_and_hold)
    model = make_model(server, context_window=60)
    agent = make_agent(model, [python_tool("sleep_async")], compactor=make_compactor(model))
    session = await make_session(agent)
    await session.run_turn("one")
    await session.run_turn("two")

    task = asyncio.create_task(session.run_turn("three"))
    await wait_until(lambda: len(server.requests) == 3)  # the summary, held
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    summary_is_held[0] = False
    task = asyncio.create_task(session.run_turn("sleep now"))
    await wait_until(sleeping.is_set)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return ours(caplog)


SUMMARY_SECRET = "summary-secret-text"  # noqa: S105


@dataclass
class Outcome:
    """What a scenario left in each place."""

    secret: str
    raised: str
    stored: str
    to_model: str
    records: list[logging.LogRecord]


async def stored_turns(session: AgentSession) -> str:
    turns = (await session.get_conversation()).turns
    return " ".join(turn.model_dump_json() for turn in turns)


def model_input(server: ScriptedProvider) -> str:
    return json.dumps([request["messages"] for request in server.requests])


async def summarizer_fails(serve: Serve, caplog: pytest.LogCaptureFixture) -> Outcome:
    def respond_with_a_failed_summary(request: dict[str, Any]) -> Reply:
        if request["messages"][0]["content"] == SUMMARY_INSTRUCTIONS:
            return error_reply(500, SUMMARY_SECRET)
        return text_reply("ok", prompt_tokens=50, completion_tokens=3)

    server = serve(respond_with_a_failed_summary)
    model = make_model(server, context_window=60)
    session = await make_session(make_agent(model, compactor=make_compactor(model)))
    await session.run_turn("one")
    await session.run_turn("two")
    caplog.clear()
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("three")
    return Outcome(
        SUMMARY_SECRET,
        str(caught.value),
        await stored_turns(session),
        model_input(server),
        ours(caplog),
    )
