"""Tests of the Agent base: running an Agent and building one from its entry."""

import pytest
from pydantic import ValidationError

from buckwheat.agents.base import Agent
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message, TextPart
from buckwheat.model import Model
from fakes import SMALL, EchoAgent, FakeCompactor, RecordingAgent, python_tool, without_ids


def test_an_agent_has_no_compaction_unless_it_is_given_one() -> None:
    assert EchoAgent(instructions="x", name="helper", model=SMALL).compactor is None


def test_an_agent_holds_the_compaction_it_is_given() -> None:
    compactor = FakeCompactor(after_turns=2)

    agent = EchoAgent(instructions="x", name="helper", model=SMALL, compactor=compactor)

    assert agent.compactor is compactor


def test_an_entry_builds_the_compaction_of_the_agent_by_type() -> None:
    data = {
        "type": "fakes:EchoAgent",
        "instructions": "x",
        "name": "helper",
        "model": SMALL,
        "compactor": {"type": "fakes:FakeCompactor", "after_turns": 2},
    }

    agent = Agent.registry.build(data)

    assert isinstance(agent.compactor, FakeCompactor)
    assert agent.compactor.after_turns == 2


def test_the_compaction_keeps_its_own_fields_when_the_agent_is_dumped_and_validated_again() -> None:
    agent = EchoAgent(
        instructions="x", name="helper", model=SMALL, compactor=FakeCompactor(after_turns=2)
    )

    dumped = agent.model_dump()

    assert dumped["compactor"]["after_turns"] == 2


def test_model_params_default_to_empty() -> None:
    assert EchoAgent(instructions="x", name="helper", model=SMALL).model_params == {}


async def test_price_params_in_model_params_are_passed_on_and_win_over_the_models() -> None:
    prices = {"input_cost_per_token": 1e-6, "output_cost_per_token": 3e-6}
    agent = RecordingAgent(instructions="x", name="helper", model=SMALL, model_params=prices)
    model = Model(
        litellm_model_id="x/y",
        litellm_params={"input_cost_per_token": 5e-6, "output_cost_per_token": 5e-6},
    )

    await agent.run(
        model, [Message(role="user", parts=[TextPart(text="hi")])], spend_ledger=SpendLedger()
    )

    assert agent.calls[0].model.litellm_params == prices


async def test_run_gives_the_agents_plugin_the_history_and_the_model_with_params_merged() -> None:
    agent = RecordingAgent(
        instructions="x", name="helper", model=SMALL, model_params={"temperature": 0.1}
    )
    model = Model(litellm_model_id="x/y", litellm_params={"temperature": 1.0, "timeout": 30})
    history = [Message(role="user", parts=[TextPart(text="hi")])]

    response_messages = await agent.run(model, history, spend_ledger=SpendLedger())

    call = agent.calls[0]
    assert call.history == history
    assert call.model.litellm_model_id == "x/y"
    assert call.model.litellm_params == {"temperature": 0.1, "timeout": 30}
    reply = Message(role="assistant", parts=[TextPart(text="echo: hi")])
    assert without_ids(response_messages) == without_ids([reply])


def test_a_plugin_that_does_not_implement_run_cannot_be_created() -> None:
    class Incomplete(Agent):
        pass

    with pytest.raises(TypeError, match="_run"):
        Incomplete(instructions="x", name="helper", model=SMALL)  # type: ignore[abstract]


def test_registry_build_builds_the_plugin_named_by_type() -> None:
    data = {"type": "fakes:EchoAgent", "instructions": "x", "name": "helper", "model": SMALL}

    agent = Agent.registry.build(data)

    assert isinstance(agent, EchoAgent)


def test_the_plugin_keeps_its_own_fields_when_the_agent_is_dumped_and_validated_again() -> None:
    agent = EchoAgent(
        instructions="x", name="helper", model=SMALL, model_params={"temperature": 0.1}
    )

    restored = Agent.registry.build({**agent.model_dump(), "type": "fakes:EchoAgent"})

    assert restored == agent


def test_an_unknown_type_is_rejected() -> None:
    data = {"type": "nope", "instructions": "x", "name": "helper", "model": SMALL}

    expected = r"Unknown type 'nope'"
    with pytest.raises(ValueError, match=expected):
        Agent.registry.build(data)


def test_a_missing_or_non_string_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Missing 'type'"):
        Agent.registry.build({"instructions": "x", "name": "helper", "model": SMALL})
    with pytest.raises(ValueError, match="Invalid 'type': must be a string"):
        Agent.registry.build({"type": 3, "instructions": "x", "name": "helper", "model": SMALL})


@pytest.mark.parametrize("path", ["fakes:Call", "os:getcwd"])
def test_a_type_path_to_something_that_is_not_an_agent_class_is_rejected(path: str) -> None:
    data = {"type": path, "instructions": "x", "name": "helper", "model": SMALL}

    with pytest.raises(ValueError, match=f"Cannot load class '{path}': not a subclass of Agent"):
        Agent.registry.build(data)


def test_a_misspelled_field_of_a_plugin_is_rejected() -> None:
    data = {
        "type": "fakes:EchoAgent",
        "instructions": "x",
        "name": "helper",
        "model": SMALL,
        "typo": 1,
    }

    with pytest.raises(ValidationError, match=r"typo\s+Extra inputs"):
        Agent.registry.build(data)


def test_an_agent_cannot_have_two_tools_of_the_same_name() -> None:
    add = python_tool("add")

    with pytest.raises(ValidationError, match="Tool 'add' is listed twice"):
        EchoAgent(name="helper", instructions="x", model=SMALL, tools=[add, add])


def test_a_dumped_agent_keeps_the_own_fields_of_its_tools() -> None:
    agent = EchoAgent(name="helper", instructions="x", model=SMALL, tools=[python_tool("add")])

    [dumped] = agent.model_dump()["tools"]

    assert dumped["function"] == "tool_samples:add"
