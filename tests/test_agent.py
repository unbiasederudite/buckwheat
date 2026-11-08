import pytest
from pydantic import ValidationError

from agent.agents.base import Agent
from agent.messages import Message, TextPart
from agent.model import Model
from fakes import EchoAgent, RecordingAgent


def test_model_params_default_to_empty() -> None:
    assert EchoAgent(instructions="x", model_name="small").model_params == {}


@pytest.mark.parametrize("param", ["model", "messages", "stream"])
def test_model_params_cannot_set_what_the_request_sets_itself(param: str) -> None:
    expected = rf"Invalid 'model_params': '{param}' is not supported"
    with pytest.raises(ValidationError, match=expected):
        EchoAgent(instructions="x", model_name="small", model_params={param: "x"})


@pytest.mark.parametrize("price_param", ["input_cost_per_token", "output_cost_per_token"])
def test_model_params_cannot_set_prices_because_they_belong_to_the_model(
    price_param: str,
) -> None:
    expected = rf"Invalid 'model_params': sets '{price_param}'"
    with pytest.raises(ValidationError, match=expected):
        EchoAgent(instructions="x", model_name="small", model_params={price_param: 1e-6})


async def test_run_gives_the_agents_plugin_the_history_and_the_model_with_params_merged() -> None:
    agent = RecordingAgent(instructions="x", model_name="small", model_params={"temperature": 0.1})
    model = Model(litellm_model_id="x/y", litellm_params={"temperature": 1.0, "timeout": 30})
    history = [Message(role="user", parts=[TextPart(text="hi")])]

    result = await agent.run(model, history)

    call = agent.calls[0]
    assert call.history == history
    assert call.model.litellm_model_id == "x/y"
    assert call.model.litellm_params == {"temperature": 0.1, "timeout": 30}
    reply = Message(role="assistant", parts=[TextPart(text="echo: hi")])
    assert result.response_messages == [reply]


def test_a_plugin_that_does_not_implement_run_cannot_be_created() -> None:
    class Incomplete(Agent):
        pass

    with pytest.raises(TypeError, match="_run"):
        Incomplete(instructions="x", model_name="small")  # type: ignore[abstract]


def test_build_plugin_builds_the_plugin_named_by_type() -> None:
    data = {"type": "fakes:EchoAgent", "instructions": "x", "model_name": "small"}

    agent = Agent.build_plugin(data)

    assert isinstance(agent, EchoAgent)


def test_the_plugin_keeps_its_own_fields_when_the_agent_is_dumped_and_validated_again() -> None:
    agent = EchoAgent(instructions="x", model_name="small", model_params={"temperature": 0.1})

    restored = Agent.build_plugin({**agent.model_dump(), "type": "fakes:EchoAgent"})

    assert restored == agent


def test_an_unknown_type_is_rejected() -> None:
    data = {"type": "nope", "instructions": "x", "model_name": "small"}

    expected = r"Unknown type 'nope'"
    with pytest.raises(ValueError, match=expected):
        Agent.build_plugin(data)


def test_a_missing_or_non_string_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Missing 'type'"):
        Agent.build_plugin({"instructions": "x", "model_name": "small"})
    with pytest.raises(ValueError, match="Invalid 'type': must be a string"):
        Agent.build_plugin({"type": 3, "instructions": "x", "model_name": "small"})


@pytest.mark.parametrize("path", ["fakes:Call", "os:getcwd"])
def test_a_type_path_to_something_that_is_not_an_agent_class_is_rejected(path: str) -> None:
    data = {"type": path, "instructions": "x", "model_name": "small"}

    with pytest.raises(ValueError, match=f"Cannot load class '{path}': not a subclass of Agent"):
        Agent.build_plugin(data)


def test_a_misspelled_field_of_a_plugin_is_rejected() -> None:
    data = {"type": "fakes:EchoAgent", "instructions": "x", "model_name": "small", "typo": 1}

    with pytest.raises(ValidationError, match=r"typo\s+Extra inputs"):
        Agent.build_plugin(data)
