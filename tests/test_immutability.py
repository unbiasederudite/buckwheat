"""Tests that value objects cannot be changed."""

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from buckwheat.message import Message, TextPart
from buckwheat.model.spend import Spend
from fakes import SMALL, EchoAgent, make_turn

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])
TURN = make_turn()
AGENT = EchoAgent(name="helper", instructions="x", model=SMALL)


@pytest.mark.parametrize(
    "assign",
    [
        pytest.param(lambda: setattr(TextPart(text="a"), "text", "b"), id="text_part"),
        pytest.param(lambda: setattr(MESSAGE, "role", "assistant"), id="message"),
        pytest.param(lambda: setattr(TURN, "agent_name", "x"), id="turn"),
        pytest.param(lambda: setattr(Spend(), "input_tokens", 1), id="spend"),
        pytest.param(lambda: setattr(AGENT, "instructions", "y"), id="agent"),
    ],
)
def test_value_objects_cannot_be_modified_after_creation(assign: Callable[[], Any]) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        assign()
