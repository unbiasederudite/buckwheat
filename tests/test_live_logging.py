"""Real calls: the events of a real model call and of a real tool loop; opt-in with `make live`."""

import json
import logging
from pathlib import Path

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import print_logs
from fakes import cause_name
from live_support import LIVE, live_config, open_config_session

pytestmark = [*LIVE, pytest.mark.usefixtures("record_debug_logs")]

SECRET = "sk-not-a-real-key-for-the-log"  # noqa: S105


def named(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == event]


async def test_a_real_tool_turn_logs_its_model_calls_its_tool_call_and_its_totals(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = await open_config_session(tmp_path, live_config())

    turn = await session.run_turn("Use the add tool to add 2 and 3, then tell me the sum.")

    calls = named(caplog, "model_call_finished")
    [tool_call] = named(caplog, "tool_call_finished")[:1]
    [finished] = named(caplog, "turn_finished")
    assert len(calls) >= 2  # the call that asks for the tool, and the answer
    assert all("gpt-4o-mini" in c.responded_model_id for c in calls)  # type: ignore[attr-defined]
    assert all(c.input_tokens > 0 and c.cost_usd > 0 for c in calls)  # type: ignore[attr-defined]
    assert calls[-1].finish_reason == "stop"  # type: ignore[attr-defined]
    assert (tool_call.tool_name, tool_call.status) == ("add", "completed")  # type: ignore[attr-defined]
    assert finished.status == "completed"  # type: ignore[attr-defined]
    called = sum(c.input_tokens for c in calls)  # type: ignore[attr-defined]
    assert finished.input_tokens == called == turn.spend.input_tokens  # type: ignore[attr-defined]
    ours = [
        r
        for r in caplog.records
        if r.name
        in {
            "buckwheat.session.turn_runner",
            "buckwheat.session.turn_saver",
            "buckwheat.model.model",
            "buckwheat.tools.base",
        }
    ]
    assert {r.turn_id for r in ours} == {finished.turn_id}  # type: ignore[attr-defined]


async def test_a_rejected_key_is_logged_by_its_type_and_never_whole(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    session = await open_config_session(tmp_path, live_config())

    with pytest.raises(TurnFailedError):
        await session.run_turn("Say hi.")

    [failed] = named(caplog, "model_call_finished")
    assert (failed.status, cause_name(failed)) == ("failed", "AuthenticationError")  # type: ignore[attr-defined]
    [finished] = named(caplog, "turn_finished")
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert SECRET not in repr([record.__dict__ for record in caplog.records])


async def test_at_debug_the_real_reply_is_in_no_log_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    print_logs()
    session = await open_config_session(tmp_path, live_config())

    turn = await session.run_turn("Reply with the single word: pong.")

    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    events = [json.loads(line) for line in lines]
    reply = turn.response_messages[0].text
    assert "turn_finished" in {e["event"] for e in events}
    assert reply not in json.dumps(events)
