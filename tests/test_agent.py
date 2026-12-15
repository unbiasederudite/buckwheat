"""Tests of the Agent base: building and running an Agent."""

from typing import Any

import pytest
from pydantic import ValidationError

import tool_samples
from buckwheat.agents.base import Agent
from buckwheat.exceptions import AgentFailedError, ModelFailedError
from buckwheat.message import Message, TextPart
from buckwheat.model import CompletionRunner, Model
from fakes import (
    SMALL,
    EchoAgent,
    FailingAgent,
    FakeCompactor,
    RecordingAgent,
    ReturningAgent,
    python_tool,
    without_ids,
)


def test_the_compactor_keeps_its_own_fields_when_the_agent_is_dumped() -> None:
    agent = EchoAgent(
        instructions="x", name="helper", model=SMALL, compactor=FakeCompactor(after_turns=2)
    )

    dumped = agent.model_dump()

    assert dumped["compactor"]["after_turns"] == 2


async def test_run_gives_the_agent_the_messages_and_the_model_as_they_are() -> None:
    agent = RecordingAgent(
        instructions="x", name="helper", model=SMALL, model_params={"temperature": 0.1}
    )
    model = Model(litellm_id="x/y", litellm_params={"temperature": 1.0, "timeout": 30})
    messages = [Message(role="user", parts=[TextPart(text="hi")])]

    response_messages = await agent.run(CompletionRunner(), model, messages)

    call = agent.calls[0]
    assert call.messages == messages
    assert call.model == model
    assert call.model.litellm_params == {"temperature": 1.0, "timeout": 30}
    reply = Message(role="assistant", parts=[TextPart(text="echo: hi")])
    assert without_ids(response_messages) == without_ids([reply])


def test_an_agent_that_does_not_implement_run_cannot_be_created() -> None:
    class Incomplete(Agent):
        pass

    with pytest.raises(TypeError, match="_run"):
        Incomplete(instructions="x", name="helper", model=SMALL)  # type: ignore[abstract]


def test_an_agent_survives_being_dumped_and_validated_again() -> None:
    agent = EchoAgent(
        instructions="x", name="helper", model=SMALL, model_params={"temperature": 0.1}
    )

    restored = EchoAgent.model_validate(agent.model_dump())

    assert restored == agent


def test_an_agent_cannot_have_two_tools_of_the_same_name() -> None:
    add = python_tool("add")

    with pytest.raises(ValidationError, match="Tool 'add' is listed twice"):
        EchoAgent(name="helper", instructions="x", model=SMALL, tools=[add, add])


def test_a_dumped_agent_keeps_the_own_fields_of_its_tools() -> None:
    agent = EchoAgent(name="helper", instructions="x", model=SMALL, tools=[python_tool("add")])

    [dumped] = agent.model_dump()["tools"]

    assert dumped["function"] == tool_samples.add


async def test_an_error_of_the_agent_is_wrapped_as_its_failure() -> None:
    agent = FailingAgent(
        instructions="x", name="helper", model=SMALL, error=RuntimeError("secret text")
    )

    with pytest.raises(AgentFailedError) as raised:
        await agent.run(
            CompletionRunner(), SMALL, [Message(role="user", parts=[TextPart(text="hi")])]
        )

    assert str(raised.value) == "Cannot run agent"
    assert isinstance(raised.value.__cause__, RuntimeError)


async def test_an_error_of_our_own_is_not_wrapped_again() -> None:
    error = ModelFailedError("Cannot call model: 3 calls made, the limit is 3")
    agent = FailingAgent(instructions="x", name="helper", model=SMALL, error=error)

    with pytest.raises(ModelFailedError) as raised:
        await agent.run(
            CompletionRunner(), SMALL, [Message(role="user", parts=[TextPart(text="hi")])]
        )

    assert raised.value is error


@pytest.mark.parametrize("max_model_calls", [0, -1, 1.0, True], ids=str)
def test_an_agent_needs_a_positive_whole_number_of_model_calls_or_none(
    max_model_calls: object,
) -> None:
    with pytest.raises(ValidationError, match="max_model_calls"):
        EchoAgent(instructions="x", name="helper", model=SMALL, max_model_calls=max_model_calls)  # type: ignore[arg-type]


def test_an_agent_accepts_one_model_call() -> None:
    agent = EchoAgent(instructions="x", name="helper", model=SMALL, max_model_calls=1)

    assert agent.max_model_calls == 1


def test_an_agent_needs_a_name() -> None:
    with pytest.raises(ValidationError, match=r"name\n\s+String should have at least 1 character"):
        EchoAgent(instructions="x", name="", model=SMALL)


def test_an_agent_needs_instructions() -> None:
    with pytest.raises(
        ValidationError, match=r"instructions\n\s+String should have at least 1 character"
    ):
        EchoAgent(instructions="", name="helper", model=SMALL)


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (None, "it returned NoneType, not a list of Messages"),
        ("a text", "it returned str, not a list of Messages"),
        (["a text"], "it returned a list holding str, not Messages"),
        ([], "it returned no Messages"),
    ],
)
async def test_run_rejects_a_result_that_is_not_a_non_empty_list_of_messages(
    response: Any, problem: str
) -> None:
    agent = ReturningAgent(instructions="x", name="helper", model=SMALL, response=response)
    messages = [Message(role="user", parts=[TextPart(text="hi")])]

    with pytest.raises(AgentFailedError) as caught:
        await agent.run(CompletionRunner(), SMALL, messages)

    assert str(caught.value) == f"Cannot run agent: {problem}"


async def test_run_gives_the_agent_no_tools_when_it_is_given_none() -> None:
    agent = RecordingAgent(instructions="x", name="helper", model=SMALL)

    await agent.run(CompletionRunner(), SMALL, [Message(role="user", parts=[TextPart(text="hi")])])

    assert agent.calls[0].tools == {}
