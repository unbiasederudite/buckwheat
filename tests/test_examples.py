"""Tests of the examples, with LiteLLM faked."""

import pytest
from examples.custom_plugins.agent import ToolLoopAgent
from examples.custom_plugins.compactor import KeepLastTurn
from examples.custom_plugins.session_store import DictSessionStore
from examples.custom_plugins.tool import ShoutTool
from examples.quick_start.main import main

from buckwheat import Harness, Model
from fakes import fake_litellm, litellm_response, litellm_tool_call, start_session


async def test_the_runnable_example_answers_a_follow_up_from_the_conversation_and_prints_the_totals(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    call = litellm_tool_call("c1", "current_time", '{"timezone": "Europe/Vienna"}')
    requests = fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[call], response_cost=0.25),
        litellm_response("It is 14:05 in Vienna.", response_cost=0.5),
        litellm_response("You asked for the time in Vienna.", response_cost=0.125),
    )

    await main()

    assert capsys.readouterr().out == (
        "It is 14:05 in Vienna.\n"
        "You asked for the time in Vienna.\n"
        "input_tokens=21 output_tokens=9 reasoning_tokens=0 cost_usd=0.875\n"
    )
    tool_results = [m["content"] for m in requests[1]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 1  # the tool ran, and its result went to the model
    follow_up_texts = [message["content"] for message in requests[-1]["messages"]]
    assert "What time is it in Vienna?" in follow_up_texts
    assert "It is 14:05 in Vienna." in follow_up_texts


async def test_the_custom_plugins_example_runs_turns_with_its_tool_store_and_compactor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call = litellm_tool_call("c1", "shout", '{"word": "hi"}')
    requests = fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[call]),
        litellm_response("HI"),
        litellm_response("second"),
        litellm_response("third"),
    )
    agent = ToolLoopAgent(
        name="helper",
        instructions="Be brief.",
        model=Model(litellm_id="openai/gpt-4o"),
        tools=[ShoutTool(name="shout")],
        compactor=KeepLastTurn(),
    )
    session = await start_session(Harness(DictSessionStore()), agent)

    for text in ("one", "two", "three"):
        await session.run_turn(text)

    assert [m["content"] for m in requests[1]["messages"] if m["role"] == "tool"] == ["HI"]
    conversation = await session.get_conversation()
    assert [turn.user_message.text for turn in conversation.turns] == ["two", "three"]
    assert conversation.compaction is not None  # the first Turn was dropped
