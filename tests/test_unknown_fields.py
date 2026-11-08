import pytest
from pydantic import BaseModel, ValidationError

from agent.cost import Cost
from agent.messages import Message, TextPart
from agent.model import Completion
from agent.turn import Turn
from agent.usage import Usage

MESSAGE = Message(role="user", parts=[TextPart(text="hi")])


@pytest.mark.parametrize(
    "instance",
    [
        TextPart(text="hi"),
        MESSAGE,
        Usage(),
        Cost(),
        Completion(message=MESSAGE, usage=Usage()),
        Turn(
            model_name="m",
            user_message=MESSAGE,
            response_messages=[],
            usage=Usage(),
            cost=Cost(),
        ),
    ],
    ids=lambda instance: type(instance).__name__,
)
def test_a_misspelled_field_is_rejected_instead_of_silently_dropped(instance: BaseModel) -> None:
    with pytest.raises(ValidationError, match="typo"):
        type(instance).model_validate({**instance.model_dump(), "typo": 1})
