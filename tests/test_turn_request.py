"""A TurnRequest refuses what cannot be run and works out the Model, params and Tools of a Turn."""

import pytest

from buckwheat.model import Model
from buckwheat.session.turn_request import TurnRequest
from fakes import HELPER, LARGE, SMALL, RecordingAgent, python_tool

ADD = python_tool("add")


@pytest.mark.parametrize("text", ["", "  \n"])
def test_a_request_with_a_blank_message_cannot_be_made(text: str) -> None:
    with pytest.raises(ValueError, match="Invalid 'prompt': it is blank"):
        TurnRequest(HELPER, text)


def test_a_request_with_a_tool_listed_twice_cannot_be_made() -> None:
    with pytest.raises(ValueError, match="Tool 'add' is listed twice"):
        TurnRequest(HELPER, "hello", tools=[ADD, ADD])


def test_a_request_takes_the_model_and_tools_it_was_given_over_the_agents() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE, tools=[ADD])

    request = TurnRequest(agent, "hello", SMALL, tools=[])

    assert request.effective_model is SMALL
    assert request.effective_tools == {}


def test_a_request_without_a_model_or_tools_has_those_of_the_agent() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE, tools=[ADD])

    request = TurnRequest(agent, "hello")

    assert request.effective_model is agent.model
    assert request.effective_tools == {ADD.name: ADD}
    assert request.effective_model_params == {}


def test_the_user_message_keeps_its_id_each_time_it_is_read() -> None:
    request = TurnRequest(HELPER, "hello")

    assert request.user_message is request.user_message
    assert request.user_message.text == "hello"


def test_params_of_the_turn_win_over_those_of_the_agent_key_by_key() -> None:
    agent = RecordingAgent(
        instructions="x",
        name="helper",
        model=SMALL,
        model_params={"temperature": 0.1, "top_p": 0.5},
    )

    request = TurnRequest(agent, "hi", model_params={"temperature": 0.9})

    assert request.effective_model_params == {"temperature": 0.9, "top_p": 0.5}


def test_params_of_the_agent_win_over_those_of_its_model() -> None:
    prices = {"input_cost_per_token": 1e-6, "output_cost_per_token": 3e-6}
    model = Model(
        litellm_id="x/y",
        litellm_params={"input_cost_per_token": 5e-6, "output_cost_per_token": 5e-6},
    )
    agent = RecordingAgent(instructions="x", name="helper", model=model, model_params=prices)

    request = TurnRequest(agent, "hi")

    assert (
        request.effective_model.with_params(request.effective_model_params).litellm_params == prices
    )
