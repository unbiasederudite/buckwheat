"""Contract every SessionStore backend must fulfil; add new backends to the fixture params."""

import contextlib
from collections.abc import Callable

import pytest
from examples.custom_plugins.session_store import DictSessionStore

from buckwheat.conversation import Compaction, Conversation
from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session_stores.base import SessionStore
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import make_turn


# The built-in store and the example one behave the same.
@pytest.fixture(
    params=[InMemorySessionStore, DictSessionStore],
    ids=["InMemorySessionStore", "DictSessionStore"],
)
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

    with contextlib.suppress(RuntimeError):
        async with store.claim_session(session_id):
            msg = "bug"
            raise RuntimeError(msg)
    async with store.claim_session(session_id):
        pass


async def test_claiming_an_unknown_session_raises(store: SessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        async with store.claim_session("missing"):
            pass


async def test_setting_the_conversation_replaces_all_its_turns_in_order(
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


async def test_setting_a_conversation_without_turns_empties_the_session(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    await store.add_turn(session_id, make_turn("one"))

    await store.set_conversation(session_id, Conversation(turns=[]))

    assert (await store.get_conversation(session_id)).turns == []


async def test_turns_added_after_setting_the_conversation_follow_it(store: SessionStore) -> None:
    session_id = await store.create_session()
    await store.set_conversation(session_id, Conversation(turns=[make_turn("summary")]))

    await store.add_turn(session_id, make_turn("next"))

    assert (await store.get_conversation(session_id)).turns == [
        make_turn("summary"),
        make_turn("next"),
    ]


async def test_setting_the_conversation_of_one_session_leaves_the_others(
    store: SessionStore,
) -> None:
    first_session_id = await store.create_session()
    second_session_id = await store.create_session()
    await store.add_turn(second_session_id, make_turn("keep"))

    await store.set_conversation(first_session_id, Conversation(turns=[make_turn("new")]))

    assert (await store.get_conversation(second_session_id)).turns == [make_turn("keep")]


async def test_setting_the_conversation_of_an_unknown_session_raises(
    store: SessionStore,
) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await store.set_conversation("missing", Conversation(turns=[make_turn("new")]))


async def test_a_new_session_has_no_compaction_and_setting_one_without_removes_the_one_it_had(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    assert (await store.get_conversation(session_id)).compaction is None  # a new Session
    compaction = Compaction(summary=make_turn("summary").user_message)
    await store.set_conversation(session_id, Conversation(compaction=compaction))

    await store.set_conversation(session_id, Conversation(turns=[make_turn("new")]))

    assert (await store.get_conversation(session_id)).compaction is None


async def test_a_session_deleted_while_it_is_claimed_can_still_leave_its_claim(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()

    async with store.claim_session(session_id):
        await store.delete_session(session_id)

    with pytest.raises(SessionNotFoundError):
        async with store.claim_session(session_id):
            pass


async def test_the_compaction_is_stored_and_stays_when_a_turn_is_added(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    compaction = Compaction(summary=make_turn("summary").user_message)
    await store.set_conversation(session_id, Conversation(compaction=compaction))

    await store.add_turn(session_id, make_turn("next"))

    assert await store.get_conversation(session_id) == Conversation(
        compaction=compaction, turns=[make_turn("next")]
    )


async def test_changing_the_turns_of_a_returned_conversation_leaves_the_store_alone(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    await store.add_turn(session_id, make_turn("one"))
    conversation = await store.get_conversation(session_id)

    conversation.turns.clear()

    assert (await store.get_conversation(session_id)).turns == [make_turn("one")]


async def test_changing_the_turns_of_a_conversation_after_setting_it_leaves_the_store_alone(
    store: SessionStore,
) -> None:
    session_id = await store.create_session()
    conversation = Conversation(turns=[make_turn("one")])
    await store.set_conversation(session_id, conversation)

    conversation.turns.append(make_turn("two"))

    assert (await store.get_conversation(session_id)).turns == [make_turn("one")]
