"""Logging through the whole stack: the real LiteLLM, a tool loop, failures and a compaction."""

import json
import logging
from typing import Any

import pytest

import sample_graphs
import tool_samples
from buckwheat.tools.python import PythonTool
from e2e_support import Scripted, Serve, make_agent, make_model
from fakes import logged, make_session
from log_support import (
    ANSWER,
    ARGUMENT,
    EVERYTHING,
    INSTRUCTIONS,
    OUTSIDE_A_TURN,
    PROVIDER_ERROR,
    SUMMARY,
    TOOL_SECRET,
    USER,
    error_text,
    respond,
    run_scenario,
    without_errors,
)
from scripted_provider import Reply, text_reply, tool_reply

pytestmark = pytest.mark.usefixtures("record_debug_logs")


async def test_a_whole_conversation_logs_every_kind_of_event_in_order(
    serve: Serve, caplog: pytest.LogCaptureFixture
) -> None:
    events = await run_scenario(serve(respond), caplog)

    names = [event.getMessage() for event in events]
    assert names[0] == "session_created"
    assert names[-1] == "session_deleted"
    assert names.count("turn_finished") == 3
    assert [e.status for e in logged(events, "turn_finished")] == [  # type: ignore[attr-defined]
        "completed",
        "completed",
        "failed",
    ]
    assert [e.status for e in logged(events, "tool_call_finished")] == [  # type: ignore[attr-defined]
        "completed",
        "failed",
    ]
    assert [e.status for e in logged(events, "compaction_finished")] == ["completed"]  # type: ignore[attr-defined]
    failed_calls = [e for e in logged(events, "model_call_finished") if e.status == "failed"]  # type: ignore[attr-defined]
    assert failed_calls[0].exc_info


async def test_every_event_inside_a_turn_carries_that_turns_ids(
    serve: Serve, caplog: pytest.LogCaptureFixture
) -> None:
    events = await run_scenario(serve(respond), caplog)

    turns = {e.turn_id for e in logged(events, "turn_finished")}  # type: ignore[attr-defined]
    inside = [e for e in events if e.getMessage() not in OUTSIDE_A_TURN]
    assert len(turns) == 3
    assert {e.turn_id for e in inside} == turns  # type: ignore[attr-defined]
    created = logged(events, "session_created")[0]
    assert {e.session_id for e in inside} == {created.session_id}  # type: ignore[attr-defined]
    for name in ("model_call_finished", "tool_call_finished", "compaction_finished"):
        assert {e.turn_id for e in logged(events, name)} <= turns  # type: ignore[attr-defined]


def error_texts(events: list[logging.LogRecord]) -> str:
    return "".join(error_text(e) for e in events)


async def test_only_the_texts_of_errors_reach_a_log_line_even_at_debug(
    serve: Serve, caplog: pytest.LogCaptureFixture
) -> None:
    events = await run_scenario(serve(respond), caplog)

    for event in events:
        assert not [m for m in EVERYTHING if m in without_errors(event)], event.__dict__
    errors = error_texts(events)
    assert PROVIDER_ERROR in errors
    assert TOOL_SECRET in errors
    assert not [m for m in (USER, ARGUMENT, ANSWER, SUMMARY, INSTRUCTIONS) if m in errors]


async def test_model_calls_made_from_worker_threads_carry_the_turn_ids(
    scripted: Scripted, caplog: pytest.LogCaptureFixture
) -> None:
    server = scripted(text_reply("one", delay=0.1), text_reply("two", delay=0.1))
    agent = make_agent(make_model(server), entrypoint=sample_graphs.build_parallel_sync)
    session = await make_session(agent)

    await session.run_turn("go")

    [finished] = logged(caplog.records, "turn_finished")
    calls = logged(caplog.records, "model_call_finished")
    assert len(calls) == 2
    assert {e.turn_id for e in calls} == {finished.turn_id}  # type: ignore[attr-defined]


async def test_the_log_of_a_tool_call_names_the_tool_as_the_agent_lists_it(
    serve: Serve, caplog: pytest.LogCaptureFixture
) -> None:
    def call_the_copy(request: dict[str, Any]) -> Reply:
        if request["messages"][-1]["role"] == "tool":
            return text_reply("done")
        return tool_reply(("c1", "my_copy", json.dumps({"text": "a", "times": 2})))

    tool = PythonTool(function=tool_samples.repeat, name="my_copy")
    session = await make_session(make_agent(make_model(serve(call_the_copy)), [tool]))

    await session.run_turn("go")

    [called] = logged(caplog.records, "tool_call_finished")
    assert (called.tool_name, called.status) == ("my_copy", "completed")  # type: ignore[attr-defined]
