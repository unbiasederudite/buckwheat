"""Real calls: the events of real Turns follow the log schema and leak no message text."""

import json
from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import print_logs, tool_agent
from live_support import LIVE, PARAMS, live_config, named_model, open_config_session
from log_support import HEAD, OPTIONAL, SCHEMA, TURN_FIELDS, kind

pytestmark = LIVE

USER, INSTRUCTIONS = "MARKER-user-text", "MARKER-instructions-text"


async def test_the_events_of_real_turns_follow_the_schema_and_hold_no_message_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = {
        **tool_agent(["add", "leaks_secret"], model_params=PARAMS),
        "instructions": INSTRUCTIONS,
    }
    config = live_config(agents={"assistant": agent})
    print_logs()
    session = await open_config_session(tmp_path, config)

    await session.run_turn(f"{USER} Use the add tool to add 2 and 3, then tell me the sum.")
    await session.run_turn("Call the leaks_secret tool once, then say done.")
    with pytest.raises(TurnFailedError):
        await session.run_turn("Say hi.", model=named_model("bad_key"))

    lines = capsys.readouterr().err.splitlines()
    events: list[dict[str, Any]] = [json.loads(line) for line in lines if line.startswith("{")]
    names = {kind(event) for event in events}
    assert {"startup", "session_created", "model_call_finished"} <= names
    assert {"tool_call_finished", "model_call_finished failed", "turn_finished"} <= names
    for event in events:
        levels, fields = SCHEMA[kind(event)]
        in_turn = event["event"] not in {"startup", "session_created"}
        expected = HEAD | fields | (TURN_FIELDS if in_turn else set())
        assert set(event) - OPTIONAL <= expected, event
        assert event["level"] in levels, event
        public = {k: v for k, v in event.items() if k != "exception"}
        assert USER not in json.dumps(public), event
        assert INSTRUCTIONS not in json.dumps(event), event  # instructions are never logged
