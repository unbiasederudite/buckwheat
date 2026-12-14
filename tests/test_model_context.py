"""A Model: its context window, and copying it with more parameters."""

import litellm
import pytest
from pydantic import ValidationError

from buckwheat.model import Model


def test_a_model_litellm_knows_has_the_context_window_litellm_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "get_model_info", lambda litellm_id: {"max_input_tokens": 4096})

    assert Model(litellm_id="openai/gpt-4o-mini").get_context_window() == 4096


def test_a_model_litellm_does_not_know_has_no_context_window_unless_it_is_set() -> None:
    unknown = Model(litellm_id="test/small")
    sized = Model(litellm_id="test/small", context_window=5000)

    assert unknown.get_context_window() is None
    assert sized.get_context_window() == 5000


def test_a_set_context_window_wins_over_the_one_litellm_knows() -> None:
    model = Model(litellm_id="openai/gpt-4o-mini", context_window=1000)

    assert model.get_context_window() == 1000


@pytest.mark.parametrize("window", [0, -5, 1.0, True], ids=repr)
def test_a_context_window_must_be_a_positive_whole_number(window: object) -> None:
    with pytest.raises(ValidationError, match="context_window"):
        Model(litellm_id="test/small", context_window=window)  # type: ignore[arg-type]


def test_a_context_window_of_one_token_is_accepted() -> None:
    assert Model(litellm_id="test/small", context_window=1).get_context_window() == 1


def test_with_params_returns_a_copy_with_the_new_params_winning() -> None:
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"temperature": 1.0, "timeout": 30})

    copy = model.with_params({"temperature": 0.1})

    assert copy.litellm_params == {"temperature": 0.1, "timeout": 30}
    assert model.litellm_params == {"temperature": 1.0, "timeout": 30}
