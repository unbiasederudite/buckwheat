"""Tests of the examples, with LiteLLM faked."""

import pytest
from examples.custom_plugins.agent import ToolLoopAgent
from examples.custom_plugins.compactor import KeepLastTurn
from examples.custom_plugins.session_store import DictSessionStore
from examples.custom_plugins.tool import ShoutTool
from examples.quick_start.main import main
from examples.static_and_dynamic.main import main as static_and_dynamic_main

from buckwheat import Harness, Model
from fakes import fake_litellm, litellm_response, litellm_tool_call, start_session


async def test_the_quick_start_example_answers_a_follow_up_with_its_second_agent(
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

    output = capsys.readouterr().out
    assert "Turn of graph_agent\nYou: What time is it in Vienna?" in output
    assert "calls tool:  current_time(timezone='Europe/Vienna')" in output
    assert "says:        It is 14:05 in Vienna." in output
    assert "Turn of langchain_agent\nYou: What did I just ask you?" in output
    assert "says:        You asked for the time in Vienna." in output
    assert "Model gpt-6-luna  (7 tokens in, 3 out, $0.250000)" in output
    assert output.endswith("Session total: 21 tokens in, 9 out, $0.875000\n")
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


async def test_the_static_and_dynamic_example_changes_only_the_model_and_tools_of_the_turn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    multiplied = litellm_tool_call("c1", "multiply", '{"a": 6, "b": 7}')
    added = litellm_tool_call("c2", "add", '{"a": 42, "b": 8}')
    divided = litellm_tool_call("c3", "divide", '{"a": 100, "b": 4}')
    subtracted = litellm_tool_call("c4", "subtract", '{"a": 25, "b": 5}')
    requests = fake_litellm(
        monkeypatch,
        litellm_response(None, tool_calls=[multiplied]),
        litellm_response(None, tool_calls=[added]),
        litellm_response("It is 50."),
        litellm_response("Es ist 50."),
        litellm_response(None, tool_calls=[divided]),
        litellm_response(None, tool_calls=[subtracted]),
        litellm_response("It is 20."),
        litellm_response("Es ist 20."),
    )

    await static_and_dynamic_main()

    output = capsys.readouterr().out
    assert "calls tool:  multiply(a=6, b=7)" in output
    assert "tool result: 50.0" in output  # a static Tool ran
    assert "tool result: 25.0" in output  # the Tool of the second Turn ran
    assert "says:        Es ist 20." in output
    first, static = "openai/gpt-6-luna", "openai/gpt-5.4-mini"
    second = "openai/gpt-6.1-terra"
    assert [r["model"] for r in requests] == [first] * 3 + [static] + [second] * 3 + [static]
    offered = [[t["function"]["name"] for t in r.get("tools") or []] for r in requests]
    assert offered[0] == ["multiply", "add", "subtract"]
    assert offered[4] == ["divide", "add", "subtract"]
