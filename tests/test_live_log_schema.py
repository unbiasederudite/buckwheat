"""Real calls: the events of real Turns follow the log schema and leak no message text."""

import pytest

from buckwheat.exceptions import TurnFailedError
from fakes import cause_name, logged, python_tool
from live_support import BAD_KEY, LIVE, live_session
from log_support import check_schema, kind, ours, whole_text, without_errors

pytestmark = [*LIVE, pytest.mark.usefixtures("record_debug_logs")]

USER, INSTRUCTIONS = "MARKER-user-text", "MARKER-instructions-text"


async def test_the_events_of_real_turns_follow_the_schema_and_hold_no_message_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tools = [python_tool("add"), python_tool("leaks_secret")]
    session = await live_session(tools, instructions=INSTRUCTIONS)

    await session.run_turn(f"{USER} Use the add tool to add 2 and 3, then tell me the sum.")
    await session.run_turn("Call the leaks_secret tool once, then say done.")
    reply = await session.run_turn("Reply with the single word: pong.")
    with pytest.raises(TurnFailedError):
        await session.run_turn("Say hi.", model=BAD_KEY)

    reply_text = reply.response_messages[0].text
    events = ours(caplog)
    names = {kind(event) for event in events}
    assert {"session_created", "model_call_finished"} <= names
    assert {"tool_call_finished", "model_call_finished failed", "turn_finished"} <= names
    for event in events:
        check_schema(event, complete=False)
        assert USER not in without_errors(event), event
        assert INSTRUCTIONS not in whole_text(event), event  # instructions are never logged
        if len(reply_text.strip()) >= 4:  # a shorter reply could be part of any number
            assert reply_text not in whole_text(event), event
    [failed_call] = [e for e in logged(events, "model_call_finished") if kind(e).endswith("failed")]
    assert cause_name(failed_call) == "AuthenticationError"
