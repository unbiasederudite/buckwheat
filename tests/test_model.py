"""Tests of copying a Model with more parameters."""

from buckwheat.model import Model


def test_with_params_returns_a_copy_with_the_new_params_winning() -> None:
    model = Model(
        litellm_model_id="openai/gpt-4o", litellm_params={"temperature": 1.0, "timeout": 30}
    )

    copy = model.with_params({"temperature": 0.1})

    assert copy.litellm_params == {"temperature": 0.1, "timeout": 30}
    assert model.litellm_params == {"temperature": 1.0, "timeout": 30}
