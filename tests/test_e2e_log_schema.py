"""The log has one schema: every event has its level, its fields and their types, no others."""

import re
from pathlib import Path
from typing import Any

import pytest

from buckwheat.logs import TextFormatter
from e2e_support import (
    make_config,
    print_logs,
    session_from_config,
    tool_agent,
)
from log_support import (
    HEAD,
    OPTIONAL,
    SCHEMA,
    TURN_FIELDS,
    kind,
    named,
    respond,
    run_scenario,
    summarizer_fails,
)

NUMBERS = {
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "turns_before",
    "turns_after",
}
LISTS = {"agent_names", "model_names", "tool_names", "offered_tool_names"}
TEXTS = {
    "session_id",
    "turn_id",
    "agent_name",
    "tool_name",
    "requested_litellm_id",
    "responded_model_id",
    "status",
    "finish_reason",
    "exception",
}


async def test_every_event_has_its_level_its_fields_and_their_types(
    tmp_path: Path,
    serve: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = await run_scenario(tmp_path, serve(respond), capsys)

    seen = {kind(event) for event in events}
    assert seen <= set(SCHEMA)
    unseen = {"compaction_finished failed", "turn_save_finished failed", "session_deleted"}
    assert set(SCHEMA) - seen == unseen
    for event in events:
        levels, fields = SCHEMA[kind(event)]
        in_turn = event["event"] not in {"startup", "session_created"}
        expected = HEAD | fields | (TURN_FIELDS if in_turn else set())
        assert set(event) - OPTIONAL <= expected, event
        assert expected <= set(event), event
        assert event["level"] in levels, event
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT[\d:.]+Z", event["time"]), event
        assert event["logger"].startswith("buckwheat."), event
        for key, value in event.items():
            if key in NUMBERS:
                assert type(value) is int, (key, event)  # a bool would not do
            elif key in LISTS:
                assert isinstance(value, list), (key, event)
            elif key in TEXTS and value is not None:
                assert isinstance(value, str), (key, event)


async def test_every_event_that_failed_has_the_traceback_of_its_error(
    tmp_path: Path,
    serve: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events = await run_scenario(tmp_path, serve(respond), capsys)

    for event in events:
        failed = "exception" in event
        assert (event.get("status") == "failed") is failed, event
        if "status" in event:
            at_info = {"turn_finished", "compaction_finished"}
            usual = "info" if event["event"] in at_info else "debug"
            assert event["level"] == ("warning" if failed else usual), event
        if failed:
            assert event["exception"].startswith(("Traceback", "  + Exception")), event


async def test_the_text_format_has_the_same_events_and_fields_as_the_json_format(
    tmp_path: Path,
    serve: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:

    config: dict[str, Any] = make_config(
        serve(respond), agents={"assistant": tool_agent(["repeat"])}
    )
    print_logs(formatter=TextFormatter())
    session = await session_from_config(tmp_path, config, "assistant")
    await session.run_turn("please use the tool")

    lines = [line for line in capsys.readouterr().err.splitlines() if line[:2] == "20"]
    seen: dict[str, set[str]] = {}
    for line in lines:
        _, level, logger_name, event, pairs = line.split(" ", 4)
        assert level in {"DEBUG", "INFO", "WARNING"}, line
        assert logger_name.startswith("buckwheat."), line
        seen[event] = set(re.findall(r"(?:^| )(\w+)=", pairs))
    calls = {"model_call_finished", "tool_call_finished"}
    assert calls | {"turn_finished"} <= set(seen)
    for event, keys in seen.items():
        fields = SCHEMA[event][1]
        assert fields <= keys <= fields | TURN_FIELDS, event  # a traceback follows on its own lines


async def test_a_failed_compaction_has_its_traceback_and_so_does_its_turn(
    tmp_path: Path,
    serve: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outcome = await summarizer_fails(tmp_path, serve, capsys)

    [failed] = named(outcome.events, "compaction_finished")
    assert set(failed) == HEAD | TURN_FIELDS | {"status", "duration_ms", "exception"}
    assert failed["status"] == "failed"
    assert "summary-secret-text" in failed["exception"]
    assert failed["level"] == "warning"
    ended = named(outcome.events, "turn_finished")[-1]
    assert "summary-secret-text" in ended["exception"]  # logs are private
