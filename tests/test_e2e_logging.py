"""Logging through the whole stack: the real LiteLLM, a tool loop, failures and a compaction."""

import json
from pathlib import Path
from typing import Any

import pytest

from buckwheat.logs import TextFormatter
from e2e_support import harness_from_config, make_config, print_logs, tool_agent
from log_support import (
    ANSWER,
    ARGUMENT,
    EVERYTHING,
    INSTRUCTIONS,
    PROVIDER_ERROR,
    SUMMARY,
    TOOL_SECRET,
    USER,
    named,
    respond,
    run_scenario,
)
from scripted_provider import Reply, ScriptedProvider, text_reply, tool_reply


async def test_a_whole_conversation_logs_every_kind_of_event_in_order(
    tmp_path: Path, serve: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    events = await run_scenario(tmp_path, serve(respond), capsys)

    names = [event["event"] for event in events]
    assert names[:2] == ["startup", "session_created"]
    assert names.count("turn_finished") == 3
    assert [e["status"] for e in named(events, "turn_finished")] == [
        "completed",
        "completed",
        "failed",
    ]
    assert [e["status"] for e in named(events, "tool_call_finished")] == ["completed", "failed"]
    assert [e["status"] for e in named(events, "compaction_finished")] == ["completed"]
    failed_calls = [e for e in named(events, "model_call_finished") if e["status"] == "failed"]
    assert failed_calls[0]["exception"]


async def test_every_event_inside_a_turn_carries_that_turns_ids(
    tmp_path: Path, serve: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    events = await run_scenario(tmp_path, serve(respond), capsys)

    turns = {e["turn_id"] for e in named(events, "turn_finished")}
    inside = [e for e in events if e["event"] not in {"startup", "session_created"}]
    assert len(turns) == 3
    assert {e["turn_id"] for e in inside} == turns
    assert {e["session_id"] for e in inside} == {named(events, "session_created")[0]["session_id"]}
    for name in ("model_call_finished", "tool_call_finished", "compaction_finished"):
        assert {e["turn_id"] for e in named(events, name)} <= turns


def without_errors(event: dict[str, Any]) -> str:
    """The event as text, minus the fields that carry the texts of errors."""
    return json.dumps({k: v for k, v in event.items() if k != "exception"})


def error_texts(events: list[dict[str, Any]]) -> str:
    return "".join(e.get("exception", "") for e in events)


async def test_only_the_texts_of_errors_reach_a_log_line_even_at_debug(
    tmp_path: Path, serve: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    events = await run_scenario(tmp_path, serve(respond), capsys)

    for event in events:
        assert not [m for m in EVERYTHING if m in without_errors(event)], event
    errors = error_texts(events)
    assert PROVIDER_ERROR in errors
    assert TOOL_SECRET in errors
    assert not [m for m in (USER, ARGUMENT, ANSWER, SUMMARY, INSTRUCTIONS) if m in errors]


async def test_model_calls_made_from_worker_threads_carry_the_turn_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    server = ScriptedProvider([text_reply("one", delay=0.1), text_reply("two", delay=0.1)]).start()
    try:
        agents = {
            "assistant": {
                "type": "langgraph",
                "instructions": "Answer briefly.",
                "model_name": "small",
                "entrypoint": "sample_graphs:build_parallel_sync",
            }
        }
        config = make_config(server, agents=agents)
        print_logs()
        session = await harness_from_config(tmp_path, config).create_session("assistant")

        await session.send_turn("go")
    finally:
        server.close()

    events = [
        json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")
    ]
    [finished] = named(events, "turn_finished")
    calls = named(events, "model_call_finished")
    assert len(calls) == 2
    assert {e["turn_id"] for e in calls} == {finished["turn_id"]}


async def test_the_text_format_logs_the_same_events_as_readable_lines(
    tmp_path: Path, serve: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    config = make_config(serve(respond), agents={"assistant": tool_agent(["repeat"])})
    print_logs("INFO", TextFormatter())
    session = await harness_from_config(tmp_path, config).create_session("assistant")

    await session.send_turn("please use the tool")

    lines = capsys.readouterr().err.splitlines()
    finished = next(line for line in lines if " turn_finished " in line)
    assert " INFO buckwheat.turn_saver turn_finished " in finished
    assert 'status="completed"' in finished
    assert not any(" model_call_finished " in line for line in lines)  # DEBUG is below INFO


async def test_the_log_of_a_tool_call_names_the_tool_as_the_config_lists_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")

    def call_the_copy(request: dict[str, Any]) -> Reply:
        if request["messages"][-1]["role"] == "tool":
            return text_reply("done")
        return tool_reply(("c1", "my_copy", json.dumps({"text": "a", "times": 2})))

    server = ScriptedProvider([], responder=call_the_copy).start()
    try:
        config = make_config(server, agents={"assistant": tool_agent(["my_copy"])})
        config["tools"]["my_copy"] = {"type": "python", "path": "tool_samples:repeat"}
        print_logs()
        session = await harness_from_config(tmp_path, config).create_session("assistant")

        await session.send_turn("go")
    finally:
        server.close()

    events = [
        json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")
    ]
    [called] = named(events, "tool_call_finished")
    assert (called["tool_name"], called["status"]) == ("my_copy", "completed")
