"""A secret in an error reaches no public place; only the error fields of the log hold it."""

import json
from pathlib import Path
from typing import Any

import pytest

from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.exceptions import TurnFailedError
from buckwheat.model import Model
from buckwheat.plugin import Plugin
from e2e_support import (
    make_config,
    print_logs,
    session_from_config,
    tool_agent,
)
from fakes import SMALL, FailingAgent, make_session
from log_support import (
    TOOL_SECRET,
    Outcome,
    events_of,
    model_input,
    stored_turns,
    summarizer_fails,
)
from scripted_provider import Reply, error_reply, text_reply, tool_reply

PROVIDER_SECRET = "sk-LEAKEDKEY123"  # noqa: S105
PLUGIN_SECRET = "plugin-secret-text"  # noqa: S105


async def tool_raises(tmp_path: Path, serve: Any, capsys: Any) -> Outcome:
    def respond(request: dict[str, Any]) -> Reply:
        if request["messages"][-1]["role"] == "tool":
            return text_reply("done")
        return tool_reply(("c1", "leaks_secret", "{}"))

    server = serve(respond)
    config = make_config(server, agents={"assistant": tool_agent(["leaks_secret"])})
    print_logs()
    session = await session_from_config(tmp_path, config, "assistant")
    await session.run_turn("go")
    return Outcome(
        TOOL_SECRET, "", await stored_turns(session), model_input(server), events_of(capsys)
    )


async def provider_rejects(tmp_path: Path, serve: Any, capsys: Any) -> Outcome:
    message = f"Incorrect API key provided: {PROVIDER_SECRET}. See the docs."
    server = serve(lambda request: error_reply(401, message))
    config = make_config(server)
    print_logs()
    session = await session_from_config(tmp_path, config, "plain")
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("go")
    return Outcome(
        PROVIDER_SECRET,
        str(caught.value),
        await stored_turns(session),
        model_input(server),
        events_of(capsys),
    )


async def plugin_raises(tmp_path: Path, serve: Any, capsys: Any) -> Outcome:
    print_logs()
    agent = FailingAgent(
        instructions="x", name="helper", model=SMALL, error=RuntimeError(PLUGIN_SECRET)
    )
    session = await make_session(agent)
    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("go")
    return Outcome(
        PLUGIN_SECRET, str(caught.value), await stored_turns(session), "", events_of(capsys)
    )


SCENARIOS = {
    "a tool function raises": (tool_raises, False),
    "the provider rejects the key": (provider_rejects, True),
    "a plugin raises": (plugin_raises, True),
    "the summarizer fails": (summarizer_fails, True),
}


@pytest.mark.parametrize("name", SCENARIOS)
async def test_a_secret_in_an_error_reaches_only_the_error_fields_of_the_end_event(
    tmp_path: Path, serve: Any, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    scenario, fails = SCENARIOS[name]
    outcome = await scenario(tmp_path, serve, capsys)

    # the words the caller sees, the Turn that is stored and what the model is sent
    assert outcome.secret not in outcome.raised
    assert outcome.secret not in outcome.stored
    assert outcome.secret not in outcome.to_model
    # every log line: the text of a failed Turn is only in the error fields of its end event
    for event in outcome.events:
        public = {key: value for key, value in event.items() if key != "exception"}
        assert outcome.secret not in json.dumps(public), event
        if event["event"] == "turn_finished" and fails:
            assert outcome.secret in event["exception"]
        # a tool's failure does not fail the Turn
        if event["event"] == "tool_call_finished" and not fails:
            assert outcome.secret in event["exception"]


def test_the_params_of_a_model_are_not_part_of_its_repr() -> None:
    model = Model(litellm_model_id="openai/x", litellm_params={"api_key": "sk-REPR-SECRET"})

    assert "sk-REPR-SECRET" not in repr(model)
    assert "openai/x" in repr(model)


@pytest.mark.parametrize(
    "plugin",
    [
        FailingAgent(
            instructions="x",
            name="helper",
            model=SMALL,
            model_params={"api_key": "sk-REPR-SECRET"},
            error=RuntimeError(),
        ),
        SummarizeCompactor(
            model=SMALL,
            model_params={"api_key": "sk-REPR-SECRET"},
            instructions="x",
            threshold=0.8,
            keep_recent_turns=1,
        ),
    ],
    ids=["agent", "compactor"],
)
def test_the_model_params_of_a_plugin_are_not_part_of_its_repr(plugin: Plugin) -> None:
    assert "sk-REPR-SECRET" not in repr(plugin)
    assert "small" in repr(plugin)
