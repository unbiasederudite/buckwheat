"""Reading a LiteLLM response."""

from types import SimpleNamespace

import pytest

from buckwheat.model.litellm_response import read_responded_litellm_id


@pytest.mark.parametrize("model", [None, ""], ids=["none", "empty"])
def test_a_response_that_names_no_model_has_no_responded_litellm_id(model: str | None) -> None:
    assert read_responded_litellm_id(SimpleNamespace(model=model)) is None


def test_the_responded_litellm_id_is_read_as_litellm_names_it() -> None:
    assert read_responded_litellm_id(SimpleNamespace(model="openai/gpt-4o")) == "openai/gpt-4o"
