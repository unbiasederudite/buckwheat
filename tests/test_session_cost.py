import pytest

from agent.cost import Cost
from agent.exceptions import AgentFailedError, SessionNotFoundError, TurnFailedError
from agent.memory.in_memory import InMemoryMemory
from agent.model import Model
from agent.usage import Usage
from fakes import (
    HELPER,
    MODELS,
    UNKNOWN_COST,
    CachedAgent,
    make_failing_manager,
    make_manager,
    make_session,
)


async def test_turn_records_the_cost_of_its_tokens_for_the_model_it_used() -> None:
    session = await make_session()

    turn = await session.send_turn("hi", requested_model_name="priced")

    assert turn.cost.input_usd == pytest.approx(1e-5)
    assert turn.cost.output_usd == pytest.approx(1e-5)


async def test_the_agents_model_params_do_not_change_the_models_prices() -> None:
    agent = HELPER.model_copy(update={"model_params": {"temperature": 0}})
    manager = make_manager(agent)
    session = await manager.create_session("helper")

    turn = await session.send_turn("hi", requested_model_name="priced")

    assert turn.cost.input_usd == pytest.approx(1e-5)
    assert turn.cost.output_usd == pytest.approx(1e-5)


async def test_session_cost_adds_the_turns_even_when_they_used_different_models() -> None:
    session = await make_session()

    for model_name in ("priced", "dear"):
        await session.send_turn("hi", requested_model_name=model_name)

    total = await session.cost()
    assert total.input_usd == pytest.approx(1e-5 + 1e-4)
    assert total.output_usd == pytest.approx(1e-5 + 1e-4)


async def test_session_cost_is_unknown_when_any_turn_has_an_unknown_cost() -> None:
    session = await make_session()

    for model_name in ("priced", "small"):
        await session.send_turn("hi", requested_model_name=model_name)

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


async def test_a_turn_that_failed_before_spending_tokens_costs_zero_on_a_priced_model() -> None:
    manager = make_failing_manager(RuntimeError("bug"))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("hi", requested_model_name="priced")

    assert await session.cost() == Cost()


async def test_each_turn_keeps_the_cost_of_its_own_model() -> None:
    memory = InMemoryMemory()
    manager = make_manager(HELPER, memory=memory)
    session = await manager.create_session("helper")

    for model_name in ("priced", "dear", "small"):
        await session.send_turn("hi", requested_model_name=model_name)

    costs = [turn.cost for turn in await memory.list_turns(session.session_id)]
    assert costs[0].input_usd == pytest.approx(1e-5)
    assert costs[1].input_usd == pytest.approx(1e-4)
    assert costs[2] == UNKNOWN_COST


async def test_cache_read_input_tokens_are_kept_summed_and_priced_with_the_cache_discount() -> None:
    known = Model(litellm_model_id="openai/gpt-4o-mini")
    cached = CachedAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(cached, models={**MODELS, "small": known})
    session = await manager.create_session("helper")

    turn = await session.send_turn("hi")
    await session.send_turn("again")

    assert turn.usage.cache_read_input_tokens == 400
    assert (await session.usage()).cache_read_input_tokens == 800
    undiscounted = known.cost(Usage(input_tokens=1000))
    assert turn.cost.input_usd is not None
    assert undiscounted.input_usd is not None
    assert turn.cost.input_usd < undiscounted.input_usd


async def test_failed_turn_keeps_the_cost_of_the_tokens_it_spent() -> None:
    spent = Usage(input_tokens=3, output_tokens=1)
    manager = make_failing_manager(AgentFailedError("boom", usage=spent))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("hi", requested_model_name="priced")

    total = await session.cost()
    assert total.input_usd == pytest.approx(3e-6)
    assert total.output_usd == pytest.approx(2e-6)
