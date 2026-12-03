"""The context window of a Model."""

import pytest
from pydantic import ValidationError

from buckwheat.model import Model


def test_a_model_litellm_knows_has_its_context_window() -> None:
    window = Model(litellm_model_id="openai/gpt-4o-mini").get_context_window()

    assert window is not None
    assert window >= 100_000


def test_a_model_litellm_does_not_know_has_no_context_window_unless_configured() -> None:
    unknown = Model(litellm_model_id="test/small")
    configured = Model(litellm_model_id="test/small", context_window=5000)

    assert unknown.get_context_window() is None
    assert configured.get_context_window() == 5000


def test_a_configured_context_window_wins_over_the_one_litellm_knows() -> None:
    model = Model(litellm_model_id="openai/gpt-4o-mini", context_window=1000)

    assert model.get_context_window() == 1000


@pytest.mark.parametrize("window", [0, -5])
def test_a_context_window_must_be_positive(window: int) -> None:
    with pytest.raises(ValidationError):
        Model(litellm_model_id="test/small", context_window=window)
