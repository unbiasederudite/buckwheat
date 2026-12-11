"""Tests of the SpendLedger."""

import pytest
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from pydantic import ValidationError

from buckwheat.ledger import SpendLedger
from buckwheat.model import Model
from buckwheat.spend import ModelCall, Spend
from fakes import fake_litellm, litellm_reply, tokens


def spend(input_tokens: int, usd: float | None) -> Spend:
    return Spend(input_tokens=input_tokens, output_tokens=1, cost_usd=usd)


def test_a_new_ledger_has_spent_nothing() -> None:
    assert SpendLedger().spend == Spend()


def test_the_spend_is_the_total_of_all_the_calls_whichever_model_answered() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", "reply", spend(10, 1.0))
    spend_ledger.record("gpt-4o-mini", "reply", spend(5, 0.5))
    spend_ledger.record("gpt-4o", "reply", spend(20, 2.0))

    assert spend_ledger.spend == Spend(input_tokens=35, output_tokens=3, cost_usd=3.5)


def test_an_unknown_cost_makes_the_total_cost_unknown() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", "reply", spend(10, 1.0))
    spend_ledger.record("gpt-4o", "reply", spend(10, None))

    assert spend_ledger.spend.cost_usd is None


def test_the_calls_are_kept_one_by_one_in_the_order_they_were_made() -> None:
    spend_ledger = SpendLedger()

    spend_ledger.record("gpt-4o", "reply", spend(10, 1.0))
    spend_ledger.record("gpt-4o-mini", "reply", spend(50, 0.5))

    assert spend_ledger.model_calls == [
        ModelCall(model_id="gpt-4o", spend=spend(10, 1.0), message_id="reply"),
        ModelCall(model_id="gpt-4o-mini", spend=spend(50, 0.5), message_id="reply"),
    ]


def test_changing_the_returned_calls_leaves_the_ledger_alone() -> None:
    spend_ledger = SpendLedger()
    spend_ledger.record("gpt-4o", "reply", spend(10, 1.0))

    spend_ledger.model_calls.clear()

    assert len(spend_ledger.model_calls) == 1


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

    [call] = spend_ledger.model_calls
    assert tokens(call.spend) == (2110, 5)


def test_a_model_call_without_the_id_of_its_reply_is_rejected() -> None:
    with pytest.raises(ValidationError, match="message_id"):
        ModelCall(model_id="gpt-4o", spend=spend(1, 0.0))  # type: ignore[call-arg]


def test_adding_spends_adds_their_reasoning_tokens() -> None:
    thought = Spend(output_tokens=1, reasoning_tokens=900)

    assert (thought + thought).reasoning_tokens == 1800
