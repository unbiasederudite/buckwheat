"""Contract every SessionStore backend must fulfil; add new backends to the fixture params."""

from collections.abc import Callable

import pytest

from buckwheat.conversation import Compaction, Conversation
from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session_stores.base import SessionStore
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import make_turn


@pytest.fixture(params=[InMemorySessionStore], ids=["in_memory"])
def store(request: pytest.FixtureRequest) -> SessionStore:
    factory: Callable[[], SessionStore] = request.param
    return factory()


async def test_turns_are_read_back_in_the_order_they_were_added(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()

    await store.add_turn(session_id, make_turn("one"))
    await store.add_turn(session_id, make_turn("two"))

    assert (await store.get_conversation(session_id)).turns == [make_turn("one"), make_turn("two")]


async def test_sessions_keep_separate_turns(store: SessionStore) -> None:
    first_session_id = await store.create_session()
    second_session_id = await store.create_session()

    await store.add_turn(first_session_id, make_turn("one"))

    assert (await store.get_conversation(first_session_id)).turns == [make_turn("one")]
    assert (await store.get_conversation(second_session_id)).turns == []


async def test_deleted_session_is_no_longer_listed(store: SessionStore) -> None:
    kept = await store.create_session()
    removed = await store.create_session()

    await store.delete_session(removed)

    assert await store.get_sessions() == [kept]


async def test_sessions_are_listed_oldest_first(store: SessionStore) -> None:
    first = await store.create_session()
    second = await store.create_session()
    third = await store.create_session()

    assert await store.get_sessions() == [first, second, third]


async def test_a_session_exists_from_its_creation_until_it_is_deleted(
    store: SessionStore,
) -> None:
    assert not await store.has_session("missing")
    session_id = await store.create_session()

    assert await store.has_session(session_id)

    await store.delete_session(session_id)
    assert not await store.has_session(session_id)


async def test_reading_an_unknown_session_raises(store: SessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await store.get_conversation("missing")


async def test_adding_to_an_unknown_session_raises(store: SessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await store.add_turn("missing", make_turn("one"))


async def test_deleting_an_unknown_session_raises(store: SessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await store.delete_session("missing")


async def fail_inside_the_slot(store: SessionStore, session_id: str) -> None:
    async with store.claim_session(session_id):
        msg = "bug"
        raise RuntimeError(msg)


async def test_a_session_cannot_be_claimed_for_a_turn_twice_at_once(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()

    async with store.claim_session(session_id):
        with pytest.raises(SessionBusyError, match=session_id):
            async with store.claim_session(session_id):
                pass


async def test_other_sessions_can_be_claimed_while_one_is_claimed(
    store: SessionStore,
) -> None:
    busy = await store.create_session()
    other = await store.create_session()

    async with store.claim_session(busy), store.claim_session(other):
        pass


async def test_a_claimed_session_is_released_when_the_turn_ends(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()

    async with store.claim_session(session_id):
        pass
    async with store.claim_session(session_id):
        pass


async def test_a_claimed_session_is_released_when_the_turn_fails(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()

    with pytest.raises(RuntimeError, match="bug"):
        await fail_inside_the_slot(store, session_id)
    async with store.claim_session(session_id):
        pass


async def test_claiming_an_unknown_session_raises(store: SessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        async with store.claim_session("missing"):
            pass


async def test_replacing_the_turns_replaces_all_of_them_in_order(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    await store.add_turn(session_id, make_turn("one"))
    await store.add_turn(session_id, make_turn("two"))

    await store.set_conversation(
        session_id, Conversation(turns=[make_turn("summary"), make_turn("two")])
    )

    assert (await store.get_conversation(session_id)).turns == [
        make_turn("summary"),
        make_turn("two"),
    ]


async def test_replacing_the_turns_with_none_empties_the_session(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    await store.add_turn(session_id, make_turn("one"))

    await store.set_conversation(session_id, Conversation(turns=[]))

    assert (await store.get_conversation(session_id)).turns == []


async def test_turns_added_after_a_replacement_follow_it(store: SessionStore) -> None:
    session_id = await store.create_session()
    await store.set_conversation(session_id, Conversation(turns=[make_turn("summary")]))

    await store.add_turn(session_id, make_turn("next"))

    assert (await store.get_conversation(session_id)).turns == [
        make_turn("summary"),
        make_turn("next"),
    ]


async def test_replacing_the_turns_of_one_session_leaves_the_others(
    store: SessionStore,
) -> None:
    first_session_id = await store.create_session()
    second_session_id = await store.create_session()
    await store.add_turn(second_session_id, make_turn("keep"))

    await store.set_conversation(first_session_id, Conversation(turns=[make_turn("new")]))

    assert (await store.get_conversation(second_session_id)).turns == [make_turn("keep")]


async def test_replacing_the_turns_of_an_unknown_session_raises(
    store: SessionStore,
) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await store.set_conversation("missing", Conversation(turns=[make_turn("new")]))


async def test_the_compacted_turns_are_stored_and_stay_when_a_turn_is_added(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    compaction = Compaction(summary=make_turn("summary").user_message)
    await store.set_conversation(session_id, Conversation(compaction=compaction))

    await store.add_turn(session_id, make_turn("next"))

    assert await store.get_conversation(session_id) == Conversation(
        compaction=compaction, turns=[make_turn("next")]
    )


async def test_the_calls_of_a_turn_are_stored_with_it(store: SessionStore) -> None:
    session_id = await store.create_session()
    turn = make_turn("one")

    await store.add_turn(session_id, turn)

    [stored] = (await store.get_conversation(session_id)).turns
    assert stored.model_calls == turn.model_calls
