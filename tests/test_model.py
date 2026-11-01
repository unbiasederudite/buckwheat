import pytest
from pydantic import ValidationError

from agent.cost import Cost
from agent.model import Model
from agent.usage import Usage
from fakes import UNKNOWN_COST


def test_cost_prices_each_side_with_the_custom_prices_in_the_litellm_params() -> None:
    model = Model(
        litellm_model_id="my/local-llama",
        litellm_params={"input_cost_per_token": 1e-6, "output_cost_per_token": 3e-6},
    )

    cost = model.cost(Usage(input_tokens=10, output_tokens=5))

    assert cost.input_usd == pytest.approx(1e-5)
    assert cost.output_usd == pytest.approx(1.5e-5)


def test_cost_uses_litellms_price_table_for_a_model_it_knows() -> None:
    model = Model(litellm_model_id="openai/gpt-4o-mini")

    cost = model.cost(Usage(input_tokens=1000, output_tokens=1000))

    assert cost.input_usd is not None
    assert cost.input_usd > 0
    assert cost.output_usd is not None
    assert cost.output_usd > 0


def test_cost_is_unknown_for_a_model_litellm_does_not_know() -> None:
    model = Model(litellm_model_id="test/not-in-the-price-table")

    assert model.cost(Usage(input_tokens=10, output_tokens=5)) == Cost(
        input_usd=None, output_usd=None
    )


@pytest.mark.parametrize(
    ("given", "missing"),
    [
        ("input_cost_per_token", "output_cost_per_token"),
        ("output_cost_per_token", "input_cost_per_token"),
    ],
)
def test_one_custom_price_without_the_other_is_rejected(given: str, missing: str) -> None:
    with pytest.raises(ValidationError, match=f"{given}.*{missing}"):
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

    with pytest.raises(ValidationError, match=param):
        Model(litellm_model_id="my/local-llama", litellm_params=prices)


def test_free_custom_prices_are_allowed() -> None:
    model = Model(
        litellm_model_id="my/local-llama",
        litellm_params={"input_cost_per_token": 0, "output_cost_per_token": 0},
    )

    assert model.cost(Usage(input_tokens=10, output_tokens=5)) == Cost(
        input_usd=0.0, output_usd=0.0
    )


def custom_priced(model_id: str = "my/local-llama") -> Model:
    return Model(
        litellm_model_id=model_id,
        litellm_params={"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
    )


def test_zero_tokens_cost_nothing_on_a_priced_model_but_stay_unknown_on_an_unpriced_one() -> None:
    assert custom_priced().cost(Usage()) == Cost(input_usd=0.0, output_usd=0.0)
    assert Model(litellm_model_id="openai/gpt-4o-mini").cost(Usage()) == Cost(
        input_usd=0.0, output_usd=0.0
    )
    assert Model(litellm_model_id="test/not-in-the-price-table").cost(Usage()) == UNKNOWN_COST


def test_each_side_is_priced_on_its_own_tokens() -> None:
    model = custom_priced()

    only_input = model.cost(Usage(input_tokens=1000))
    only_output = model.cost(Usage(output_tokens=1000))

    assert only_input.input_usd == pytest.approx(1e-3)
    assert only_input.output_usd == 0.0
    assert only_output.input_usd == 0.0
    assert only_output.output_usd == pytest.approx(2e-3)


def test_very_large_token_counts_are_priced_without_overflow() -> None:
    cost = custom_priced().cost(Usage(input_tokens=2_000_000_000, output_tokens=2_000_000_000))

    assert cost.input_usd == pytest.approx(2000.0)
    assert cost.output_usd == pytest.approx(4000.0)


def test_custom_prices_override_the_price_table_for_a_model_litellm_knows() -> None:
    model = Model(
        litellm_model_id="openai/gpt-4o-mini",
        litellm_params={"input_cost_per_token": 1.0, "output_cost_per_token": 2.0},
    )

    cost = model.cost(Usage(input_tokens=10, output_tokens=5))

    assert cost == Cost(input_usd=10.0, output_usd=10.0)


@pytest.mark.parametrize("model_id", ["", "openai/", "/", "a/b/c/d"])
def test_odd_model_ids_have_an_unknown_cost_and_do_not_raise(model_id: str) -> None:
    model = Model(litellm_model_id=model_id)

    assert model.cost(Usage(input_tokens=10, output_tokens=5)) == UNKNOWN_COST


def test_the_provider_prefix_does_not_change_the_price_of_a_known_model() -> None:
    usage = Usage(input_tokens=1000, output_tokens=500)

    with_prefix = Model(litellm_model_id="openai/gpt-4o-mini").cost(usage)
    without_prefix = Model(litellm_model_id="gpt-4o-mini").cost(usage)

    assert with_prefix == without_prefix


def test_cost_is_tokens_times_the_price_in_litellms_table() -> None:
    import litellm

    prices = litellm.model_cost["gpt-4o-mini"]
    cost = Model(litellm_model_id="openai/gpt-4o-mini").cost(
        Usage(input_tokens=1234, output_tokens=567)
    )

    assert cost.input_usd == pytest.approx(1234 * prices["input_cost_per_token"])
    assert cost.output_usd == pytest.approx(567 * prices["output_cost_per_token"])


async def test_cost_agrees_with_what_litellm_itself_reports_for_a_call() -> None:
    import litellm

    response = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="ok",
    )
    usage = Usage(
        input_tokens=response.usage.prompt_tokens, output_tokens=response.usage.completion_tokens
    )

    cost = Model(litellm_model_id="openai/gpt-4o-mini").cost(usage)

    assert cost.input_usd is not None
    assert cost.output_usd is not None
    assert cost.input_usd + cost.output_usd == pytest.approx(
        response._hidden_params["response_cost"]
    )


def test_a_known_provider_with_an_unknown_model_has_an_unknown_cost() -> None:
    model = Model(litellm_model_id="openai/this-model-does-not-exist")

    assert model.cost(Usage(input_tokens=10, output_tokens=5)) == UNKNOWN_COST


def test_cache_read_input_tokens_are_priced_at_the_cache_rate_in_litellms_table() -> None:
    import litellm

    prices = litellm.model_cost["gpt-4o-mini"]
    model = Model(litellm_model_id="openai/gpt-4o-mini")

    cost = model.cost(Usage(input_tokens=1000, cache_read_input_tokens=400))

    expected = 600 * prices["input_cost_per_token"] + 400 * prices["cache_read_input_token_cost"]
    assert cost.input_usd == pytest.approx(expected)


def test_the_cache_discount_makes_a_cached_prompt_cheaper() -> None:
    model = Model(litellm_model_id="openai/gpt-4o-mini")

    plain = model.cost(Usage(input_tokens=1000))
    cached = model.cost(Usage(input_tokens=1000, cache_read_input_tokens=1000))

    assert plain.input_usd is not None
    assert cached.input_usd is not None
    assert cached.input_usd < plain.input_usd


def test_custom_prices_have_no_cache_rate_so_cached_tokens_cost_the_full_input_price() -> None:
    cost = custom_priced().cost(
        Usage(input_tokens=1000, cache_read_input_tokens=400, cache_write_input_tokens=200)
    )

    assert cost.input_usd == pytest.approx(1000 * 1e-6)


def test_cached_tokens_on_an_unknown_model_stay_unknown() -> None:
    model = Model(litellm_model_id="test/not-in-the-price-table")

    assert model.cost(Usage(input_tokens=1000, cache_read_input_tokens=400)) == UNKNOWN_COST


def test_cache_write_input_tokens_are_priced_at_the_write_rate_in_litellms_table() -> None:
    import litellm

    prices = litellm.model_cost["claude-sonnet-5"]
    model = Model(litellm_model_id="anthropic/claude-sonnet-5")

    cost = model.cost(
        Usage(input_tokens=1000, cache_read_input_tokens=400, cache_write_input_tokens=200)
    )

    expected = (
        400 * prices["input_cost_per_token"]
        + 400 * prices["cache_read_input_token_cost"]
        + 200 * prices["cache_creation_input_token_cost"]
    )
    assert cost.input_usd == pytest.approx(expected)
