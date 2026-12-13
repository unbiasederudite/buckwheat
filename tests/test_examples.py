"""Tests of the runnable example, with LiteLLM faked."""

import pytest
from examples.quick_start.main import main

from buckwheat.tools.python import PythonTool
from fakes import fake_litellm, litellm_response, litellm_tool_call


async def test_the_runnable_example_answers_a_follow_up_from_the_history_and_prints_the_totals(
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
    follow_up_texts = [message["content"] for message in requests[-1]["messages"]]
    assert "What time is it in Vienna?" in follow_up_texts
    assert "It is 14:05 in Vienna." in follow_up_texts


def test_the_example_tool_describes_its_parameter_to_the_model() -> None:
    tool = PythonTool(function="examples.quick_start.tools:current_time")

    assert "IANA timezone name" in tool.input_schema["properties"]["timezone"]["description"]
