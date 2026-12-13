"""Tests of the cost of a Turn and of a Session."""

import pytest

from buckwheat.exceptions import AgentFailedError, SessionNotFoundError, TurnFailedError
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import (
    FAKE_COST_USD,
    HELPER,
    SMALL,
    AnsweredByAgent,
    FailingAgent,
    by_model,
    make_failing_session,
    make_session,
    make_turn,
    tokens,
)


async def test_turn_records_the_cost_the_agent_reported() -> None:
    session = await make_session()

    turn = await session.run_turn("hi")

    assert turn.spend.cost_usd == FAKE_COST_USD
    assert by_model(turn)["test/small"].cost_usd == FAKE_COST_USD


async def test_turn_keeps_the_usage_and_cost_of_each_answering_model_apart() -> None:
    mini = Spend(input_tokens=1000, output_tokens=100)
    big = Spend(input_tokens=200, output_tokens=50)
    answered = {
        "gpt-4o-mini": mini.model_copy(update={"cost_usd": 0.5}),
        "gpt-4o": big.model_copy(update={"cost_usd": 2.0}),
    }
    agent = AnsweredByAgent(instructions="Be brief.", name="helper", model=SMALL, answered=answered)
    session = await make_session(agent)

    turn = await session.run_turn("hi")

    assert list(by_model(turn)) == ["gpt-4o-mini", "gpt-4o"]
    assert by_model(turn) == answered
    assert tokens(turn.spend) == tokens(mini + big)
    assert turn.spend.cost_usd == 2.5


async def test_session_cost_adds_the_costs_of_its_turns() -> None:
    session = await make_session()

    await session.run_turn("one")
    await session.run_turn("two")

    assert (await session.get_spend()).cost_usd == 2 * FAKE_COST_USD


async def test_session_cost_is_unknown_when_any_turn_has_an_unknown_cost() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    await store.add_turn(session.id, make_turn(cost_usd=1.0))
    await store.add_turn(session.id, make_turn(cost_usd=None))

    assert (await session.get_spend()).cost_usd is None


async def test_a_session_without_turns_costs_nothing() -> None:
    session = await make_session()

    assert (await session.get_spend()).cost_usd == 0.0


async def test_cost_of_a_session_deleted_from_the_session_store_raises() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    await store.delete_session(session.id)

    with pytest.raises(SessionNotFoundError, match=session.id):
        await session.get_spend()


async def test_a_turn_that_failed_before_spending_tokens_costs_zero() -> None:
    session = await make_failing_session(RuntimeError("bug"))

    with pytest.raises(TurnFailedError):
        await session.run_turn("hi")

    assert (await session.get_spend()).cost_usd == 0.0


async def test_failed_turn_keeps_the_usage_and_cost_of_the_model_that_answered() -> None:
    spent = Spend(input_tokens=1000, output_tokens=100)
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=AgentFailedError("boom"),
        spent={"gpt-4o": spent.model_copy(update={"cost_usd": 0.75})},
    )
    session = await make_session(agent)

    with pytest.raises(TurnFailedError):
        await session.run_turn("hi")

    assert (await session.get_spend()).cost_usd == 0.75
    [turn] = (await session._stored_session.get_conversation()).turns
    assert list(by_model(turn)) == ["gpt-4o"]
    assert tokens(turn.spend) == tokens(spent)
