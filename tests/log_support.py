"""What several log test files share: the schema, a logged conversation, a failing one."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import (
    make_config,
    print_logs,
    session_from_config,
    tool_agent,
)
from fakes import SUMMARY_INSTRUCTIONS
from scripted_provider import Reply, ScriptedProvider, error_reply, text_reply, tool_reply

HEAD = {"time", "level", "logger", "event"}

TURN_FIELDS = {"session_id", "turn_id", "agent_name"}

# event, with " failed" if its failure has other fields:
# (levels it may have, the fields it always has beside HEAD and the ids)
SCHEMA: dict[str, tuple[set[str], set[str]]] = {
    "startup": ({"info"}, {"agent_names", "model_names", "tool_names", "session_store"}),
    "session_created": ({"info"}, {"session_id"}),
    "session_deleted": ({"info"}, {"session_id"}),
    "turn_finished": (
        {"info", "warning"},
        {
            "requested_litellm_id",
            "offered_tool_names",
            "status",
            "duration_ms",
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cost_usd",
        },
    ),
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
            "cost_usd",
            "duration_ms",
            "finish_reason",
        },
    ),
    "model_call_finished failed": ({"warning"}, {"status", "requested_litellm_id", "duration_ms"}),
    "tool_call_finished": ({"debug", "warning"}, {"status", "tool_name", "duration_ms"}),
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
}

OPTIONAL = {"exception"}  # the formatter adds it to an event logged with `exc_info`


def kind(event: dict[str, Any]) -> str:
    failed = f"{event['event']} failed"
    return failed if event.get("status") == "failed" and failed in SCHEMA else event["event"]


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
    tmp_path: Path, provider: ScriptedProvider, capsys: pytest.CaptureFixture[str]
) -> list[dict[str, Any]]:
    agent = {**tool_agent(["repeat", "leaks_secret"]), "instructions": INSTRUCTIONS}
    compactor = {
        "type": "summarize",
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    config = make_config(provider, agents={"assistant": agent}, compactor=compactor)
    config["models"]["small"]["context_window"] = 60
    print_logs()
    session = await session_from_config(tmp_path, config, "assistant")

    await session.run_turn(f"{USER} please use the tool")
    await session.run_turn("reveal the secret")
    with pytest.raises(TurnFailedError):
        await session.run_turn("explode now")

    lines = capsys.readouterr().err.splitlines()
    return [json.loads(line) for line in lines if line.startswith("{")]


def named(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] == name]


SUMMARY_SECRET = "summary-secret-text"  # noqa: S105


@dataclass
class Outcome:
    """What a scenario left in each place."""

    secret: str
    raised: str
    stored: str
    to_model: str
    events: list[dict[str, Any]]


def events_of(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    lines = capsys.readouterr().err.splitlines()
    return [json.loads(line) for line in lines if line.startswith("{")]


async def stored_turns(session: Any) -> str:
    turns = (await session._stored_session.get_conversation()).turns
    return " ".join(turn.model_dump_json() for turn in turns)


def model_input(server: ScriptedProvider) -> str:
    return json.dumps([request["messages"] for request in server.requests])


async def summarizer_fails(tmp_path: Path, serve: Any, capsys: Any) -> Outcome:
    def respond(request: dict[str, Any]) -> Reply:
        if request["messages"][0]["content"] == SUMMARY_INSTRUCTIONS:
            return error_reply(500, SUMMARY_SECRET)
        return text_reply("ok", prompt_tokens=50, completion_tokens=3)

    server = serve(respond)
    compactor = {
        "type": "summarize",
        "model": "small",
        "instructions": SUMMARY_INSTRUCTIONS,
        "threshold": 0.8,
        "keep_recent_turns": 1,
    }
    config = make_config(server, compactor=compactor)
    config["models"]["small"]["context_window"] = 60
    print_logs()
    session = await session_from_config(tmp_path, config, "plain")
    await session.run_turn("one")
    await session.run_turn("two")
    capsys.readouterr()
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("three")
    return Outcome(
        SUMMARY_SECRET,
        str(caught.value),
        await stored_turns(session),
        model_input(server),
        events_of(capsys),
    )


def events(caplog: pytest.LogCaptureFixture) -> dict[str, logging.LogRecord]:
    return {record.getMessage(): record for record in caplog.records}
