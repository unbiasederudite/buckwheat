"""Tests of the cost of a Turn and of a Session."""

import pytest

from buckwheat.cost import Cost
from buckwheat.exceptions import AgentFailedError, SessionNotFoundError, TurnFailedError
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.spend import Spend
from buckwheat.usage import Usage
from fakes import (
    FAKE_COST,
    HELPER,
    UNKNOWN_COST,
    AnsweredByAgent,
    FailingAgent,
    make_failing_manager,
    make_manager,
    make_session,
    make_turn,
)


async def test_turn_records_the_cost_the_agent_reported() -> None:
    session = await make_session()

    turn = await session.send_turn("hi")

    assert turn.cost == FAKE_COST
    assert turn.spend["test/small"].cost == FAKE_COST


async def test_turn_keeps_the_usage_and_cost_of_each_answering_model_apart() -> None:
    mini = Usage(input_tokens=1000, output_tokens=100)
    big = Usage(input_tokens=200, output_tokens=50)
    answered = {
        "gpt-4o-mini": Spend(usage=mini, cost=Cost(usd=0.5)),
        "gpt-4o": Spend(usage=big, cost=Cost(usd=2.0)),
    }
    agent = AnsweredByAgent(instructions="Be brief.", model_name="small", answered=answered)
    session = await make_manager(agent).create_session("helper")

    turn = await session.send_turn("hi")

    assert list(turn.spend) == ["gpt-4o-mini", "gpt-4o"]
    assert turn.spend == answered
    assert turn.usage == mini + big
    assert turn.cost == Cost(usd=2.5)


async def test_session_cost_adds_the_costs_of_its_turns() -> None:
    session = await make_session()

    await session.send_turn("one")
    await session.send_turn("two")

    assert await session.cost() == FAKE_COST + FAKE_COST


async def test_session_cost_is_unknown_when_any_turn_has_an_unknown_cost() -> None:
    memory = InMemoryMemory()
    session = await make_manager(HELPER, memory=memory).create_session("helper")
    await memory.add_turn(session.session_id, make_turn(cost=Cost(usd=1.0)))
    await memory.add_turn(session.session_id, make_turn(cost=UNKNOWN_COST))

    assert await session.cost() == UNKNOWN_COST


async def test_a_session_without_turns_costs_nothing() -> None:
    session = await make_session()

    assert await session.cost() == Cost()


async def test_cost_of_a_session_deleted_from_the_memory_raises() -> None:
    memory = InMemoryMemory()
    manager = make_manager(HELPER, memory=memory)
    session = await manager.create_session("helper")
    await memory.delete_session(session.session_id)

    with pytest.raises(SessionNotFoundError, match=session.session_id):
        await session.cost()


async def test_a_turn_that_failed_before_spending_tokens_costs_zero() -> None:
    manager = make_failing_manager(RuntimeError("bug"))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("hi")

    assert await session.cost() == Cost()


async def test_failed_turn_keeps_the_usage_and_cost_of_the_model_that_answered() -> None:
    spent = Usage(input_tokens=1000, output_tokens=100)
    agent = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=AgentFailedError("boom"),
        spent={"gpt-4o": Spend(usage=spent, cost=Cost(usd=0.75))},
    )
    session = await make_manager(agent).create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("hi")

    assert await session.cost() == Cost(usd=0.75)
    [turn] = await session._memory.list_turns(session.session_id)
    assert list(turn.spend) == ["gpt-4o"]
    assert turn.usage == spent
