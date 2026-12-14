"""A secret in an error reaches no public place; only the error of a log record holds it."""

from typing import Any

import pytest

from buckwheat.exceptions import TurnFailedError
from buckwheat.message import ToolResultPart
from e2e_support import Serve, make_agent, make_model
from fakes import SMALL, FailingAgent, make_session, python_tool
from log_support import (
    TOOL_SECRET,
    Outcome,
    error_text,
    model_input,
    ours,
    stored_turns,
    summarizer_fails,
    without_errors,
)
from scripted_provider import Reply, error_reply, text_reply, tool_reply

PROVIDER_SECRET = "sk-LEAKEDKEY123"  # noqa: S105
PLUGIN_SECRET = "plugin-secret-text"  # noqa: S105

pytestmark = pytest.mark.usefixtures("record_debug_logs")


async def tool_raises(serve: Serve, caplog: pytest.LogCaptureFixture) -> Outcome:
    def respond(request: dict[str, Any]) -> Reply:
        if request["messages"][-1]["role"] == "tool":
            return text_reply("done")
        return tool_reply(("c1", "leaks_secret", "{}"))

    server = serve(respond)
    session = await make_session(make_agent(make_model(server), [python_tool("leaks_secret")]))
    turn = await session.run_turn("go")
    [result] = [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert (result.is_error, result.text) == (True, "Cannot run tool")  # only the error type
    return Outcome(
        TOOL_SECRET,
        turn.response_messages[-1].text,
        await stored_turns(session),
        model_input(server),
        ours(caplog),
    )


async def provider_rejects(serve: Serve, caplog: pytest.LogCaptureFixture) -> Outcome:
    message = f"Incorrect API key provided: {PROVIDER_SECRET}. See the docs."
    server = serve(lambda request: error_reply(401, message))
    session = await make_session(make_agent(make_model(server)))
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("go")
    return Outcome(
        PROVIDER_SECRET,
        str(caught.value),
        await stored_turns(session),
        model_input(server),
        ours(caplog),
    )


async def plugin_raises(serve: Serve, caplog: pytest.LogCaptureFixture) -> Outcome:
    agent = FailingAgent(
        instructions="x", name="helper", model=SMALL, error=RuntimeError(PLUGIN_SECRET)
    )
    session = await make_session(agent)
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("go")
    return Outcome(PLUGIN_SECRET, str(caught.value), await stored_turns(session), "", ours(caplog))


SCENARIOS = {
    "a tool function raises": (tool_raises, False),
    "the provider rejects the key": (provider_rejects, True),
    "a plugin raises": (plugin_raises, True),
    "the summarizer fails": (summarizer_fails, True),
}


@pytest.mark.parametrize("name", SCENARIOS)
async def test_a_secret_in_an_error_reaches_only_the_error_fields_of_the_end_event(
    serve: Serve, caplog: pytest.LogCaptureFixture, name: str
) -> None:
    scenario, fails = SCENARIOS[name]
    outcome = await scenario(serve, caplog)

    # the words the caller sees, the Turn that is stored and what the model is sent
    assert outcome.secret not in outcome.raised
    assert outcome.secret not in outcome.stored
    assert outcome.secret not in outcome.to_model
    # every log line: the text of a failed Turn is only in the error of its end event
    for event in outcome.records:
        assert outcome.secret not in without_errors(event), event.__dict__
    # a tool's failure does not fail the Turn, so its secret is in the end event of the tool call
    end_event_name = "turn_finished" if fails else "tool_call_finished"
    end_events = [event for event in outcome.records if event.getMessage() == end_event_name]
    assert end_events
    for event in end_events:
        assert outcome.secret in error_text(event)
