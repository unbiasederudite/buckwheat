import pytest
from pydantic import ValidationError

from agent.model import Model


@pytest.mark.parametrize(
    ("given", "missing"),
    [
        ("input_cost_per_token", "output_cost_per_token"),
        ("output_cost_per_token", "input_cost_per_token"),
    ],
)
def test_one_custom_price_without_the_other_is_rejected(given: str, missing: str) -> None:
    expected = rf"Invalid 'litellm_params': sets '{given}' but not '{missing}'"
    with pytest.raises(ValidationError, match=expected):
        Model(litellm_model_id="my/local-llama", litellm_params={given: 1e-6})


@pytest.mark.parametrize("param", ["input_cost_per_token", "output_cost_per_token"])
@pytest.mark.parametrize(
    "bad_price",
    ["1e-6", None, True, -1e-6, float("nan"), float("inf")],
    ids=["string", "none", "bool", "negative", "nan", "inf"],
)
def test_a_custom_price_must_be_a_finite_number_of_at_least_zero(
    param: str, bad_price: object
) -> None:
    prices = {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6, param: bad_price}

    with pytest.raises(
        ValidationError, match=rf"Invalid 'litellm_params': '{param}' must be a number"
    ):
        Model(litellm_model_id="my/local-llama", litellm_params=prices)


@pytest.mark.parametrize("param", ["model", "messages", "stream"])
def test_params_that_the_request_sets_itself_or_that_change_the_reply_are_rejected(
    param: str,
) -> None:
    expected = rf"Invalid 'litellm_params': '{param}' is not supported"
    with pytest.raises(ValidationError, match=expected):
        Model(litellm_model_id="openai/gpt-4o", litellm_params={param: "x"})


def test_with_params_returns_a_copy_with_the_new_params_winning() -> None:
    model = Model(
        litellm_model_id="openai/gpt-4o", litellm_params={"temperature": 1.0, "timeout": 30}
    )

    copy = model.with_params({"temperature": 0.1})

    assert copy.litellm_params == {"temperature": 0.1, "timeout": 30}
    assert model.litellm_params == {"temperature": 1.0, "timeout": 30}
