import pytest
from pydantic import ValidationError

from agent.agent import Agent


def test_default_model_must_be_one_of_the_allowed_models() -> None:
    with pytest.raises(ValidationError, match="default_model"):
        Agent(instructions="x", framework="echo", models=["small"], default_model="large")
