"""Tests that unknown fields are rejected."""

import pytest
from pydantic import BaseModel, ValidationError

from buckwheat.cost import Cost
from buckwheat.messages import Message, TextPart
from buckwheat.turn import Turn
from buckwheat.usage import Usage

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])


@pytest.mark.parametrize(
    "instance",
    [
        TextPart(text="hi"),
        MESSAGE,
        Usage(),
        Cost(),
        Turn(
            turn_id="t1",
            requested_model_id="m",
            user_message=MESSAGE,
            response_messages=[],
            spend={},
        ),
    ],
    ids=lambda instance: type(instance).__name__,
)
def test_a_misspelled_field_is_rejected_instead_of_silently_dropped(instance: BaseModel) -> None:
    with pytest.raises(ValidationError, match="typo"):
        type(instance).model_validate({**instance.model_dump(), "typo": 1})
