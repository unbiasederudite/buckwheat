import pytest
from litellm.llms.anthropic.chat.transformation import AnthropicConfig

from agent.cost import Cost
from agent.ledger import SpendLedger
from agent.model import Model
from agent.spend import Spend
from agent.usage import Usage
from fakes import fake_litellm, litellm_reply


def spend(input_tokens: int, usd: float | None) -> Spend:
    return Spend(usage=Usage(input_tokens=input_tokens, output_tokens=1), cost=Cost(usd=usd))


def test_a_new_ledger_has_spent_nothing() -> None:
    assert SpendLedger().spend == {}


def test_calls_of_one_model_add_up_and_other_models_stay_apart() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", spend(10, 1.0))
    spend_ledger.record("gpt-4o-mini", spend(5, 0.5))
    spend_ledger.record("gpt-4o", spend(20, 2.0))

    assert spend_ledger.spend == {
        "gpt-4o": spend(30, 3.0).model_copy(
            update={"usage": Usage(input_tokens=30, output_tokens=2)}
        ),
        "gpt-4o-mini": spend(5, 0.5),
    }


def test_an_unknown_cost_makes_that_models_cost_unknown() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", spend(10, 1.0))
    spend_ledger.record("gpt-4o", spend(10, None))

    assert spend_ledger.spend["gpt-4o"].cost == Cost(usd=None)


def test_the_context_is_the_tokens_in_and_out_of_the_last_call() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", spend(10, 1.0))
    spend_ledger.record("gpt-4o-mini", spend(50, 0.5))

    assert spend_ledger.context_tokens == 51


def test_a_ledger_with_no_calls_has_an_unknown_context() -> None:
    assert SpendLedger().context_tokens is None


async def test_the_context_of_an_anthropic_reply_counts_its_cached_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM turns Anthropic's separate cache counts into one prompt_tokens that holds them."""
    raw = {
        "input_tokens": 10,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 2000,
        "output_tokens": 5,
    }
    usage = AnthropicConfig().calculate_usage(usage_object=raw, reasoning_content=None)
    fake_litellm(monkeypatch, litellm_reply("ok", usage=usage))
    spend_ledger = SpendLedger()

    await Model(litellm_model_id="anthropic/claude-test").acomplete(
        "Be brief.", [], spend_ledger=spend_ledger
    )

    assert spend_ledger.context_tokens == 2115
