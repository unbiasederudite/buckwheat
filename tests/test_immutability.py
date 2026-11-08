from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from agent.agents.base import AgentResult
from agent.cost import Cost
from agent.messages import Message, TextPart
from agent.usage import Usage
from fakes import EchoAgent, make_turn

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])
TURN = make_turn()
AGENT = EchoAgent(instructions="x", model_name="m")
RESULT = AgentResult(response_messages=[], usage=Usage())


@pytest.mark.parametrize(
    "assign",
    [
        pytest.param(lambda: setattr(TextPart(text="a"), "text", "b"), id="text_part"),
        pytest.param(lambda: setattr(MESSAGE, "role", "assistant"), id="message"),
        pytest.param(lambda: setattr(TURN, "error_message", "x"), id="turn"),
        pytest.param(lambda: setattr(Usage(), "input_tokens", 1), id="usage"),
        pytest.param(lambda: setattr(Cost(), "input_usd", 1.0), id="cost"),
        pytest.param(lambda: setattr(AGENT, "instructions", "y"), id="agent"),
        pytest.param(lambda: setattr(RESULT, "usage", Usage(input_tokens=1)), id="agent_result"),
    ],
)
def test_value_objects_cannot_be_modified_after_creation(assign: Callable[[], Any]) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        assign()
