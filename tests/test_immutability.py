from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from agent.agent import Agent
from agent.cost import Cost
from agent.messages import Message, TextPart
from agent.turn import Turn
from agent.usage import Usage

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])
TURN = Turn(
    agent_name="a",
    model_name="m",
    user_message=MESSAGE,
    response_messages=[],
    usage=Usage(),
    cost=Cost(),
)
AGENT = Agent(
    instructions="x", framework_name="f", allowed_model_names=["m"], default_model_name="m"
)


@pytest.mark.parametrize(
    "assign",
    [
        pytest.param(lambda: setattr(TextPart(text="a"), "text", "b"), id="text_part"),
        pytest.param(lambda: setattr(MESSAGE, "role", "assistant"), id="message"),
        pytest.param(lambda: setattr(TURN, "error", "x"), id="turn"),
        pytest.param(lambda: setattr(Usage(), "input_tokens", 1), id="usage"),
        pytest.param(lambda: setattr(Cost(), "input_usd", 1.0), id="cost"),
        pytest.param(lambda: setattr(AGENT, "instructions", "y"), id="agent"),
    ],
)
def test_value_objects_cannot_be_modified_after_creation(assign: Callable[[], Any]) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        assign()
