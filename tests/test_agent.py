import pytest
from pydantic import ValidationError

from agent.agent import Agent


def test_default_model_name_must_be_one_of_the_allowed_model_names() -> None:
    with pytest.raises(ValidationError, match="default_model_name"):
        Agent(
            instructions="x",
            framework_name="echo",
            allowed_model_names=["small"],
            default_model_name="large",
        )
