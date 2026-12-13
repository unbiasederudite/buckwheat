"""Tests that unknown fields are rejected."""

import pytest
from pydantic import BaseModel, ValidationError

from buckwheat.message import Message, TextPart
from buckwheat.model.spend import Spend
from buckwheat.turn import Turn

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])


@pytest.mark.parametrize(
    "instance",
    [
        TextPart(text="hi"),
        MESSAGE,
        Spend(),
        Turn(
            id="t1",
            agent_name="helper",
            user_message=MESSAGE,
            response_messages=[],
            model_calls=[],
        ),
    ],
    ids=lambda instance: type(instance).__name__,
)
def test_a_misspelled_field_is_rejected_instead_of_silently_dropped(instance: BaseModel) -> None:
    with pytest.raises(ValidationError, match="typo"):
        type(instance).model_validate({**instance.model_dump(), "typo": 1})
