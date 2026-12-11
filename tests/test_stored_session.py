"""A StoredSession is one Session as the store holds it: its id, its Conversation and its claim."""

import pytest

from buckwheat.conversation import Conversation
from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import make_turn


async def open_stored(store: InMemorySessionStore) -> StoredSession:
    return StoredSession(store, await store.create_session())


async def test_it_knows_the_id_of_its_session() -> None:
    assert StoredSession(InMemorySessionStore(), "s1").id == "s1"


async def test_the_turns_added_are_all_listed_in_order() -> None:
    stored = await open_stored(InMemorySessionStore())

    await stored.add_turn(make_turn("one"))
    await stored.add_turn(make_turn("two"))

    assert (await stored.get_conversation()).turns == [make_turn("one"), make_turn("two")]


async def test_setting_the_history_replaces_it() -> None:
    stored = await open_stored(InMemorySessionStore())
    await stored.add_turn(make_turn("one"))

    await stored.set_conversation(Conversation(turns=[make_turn("summary")]))

    assert (await stored.get_conversation()).turns == [make_turn("summary")]


async def test_it_touches_only_its_own_session() -> None:
    store = InMemorySessionStore()
    first, second = await open_stored(store), await open_stored(store)

    await first.add_turn(make_turn("one"))

    assert (await second.get_conversation()).turns == []


async def test_claiming_it_claims_its_session_in_the_store() -> None:
    store = InMemorySessionStore()
    stored = await open_stored(store)

    async with stored.claim():
        with pytest.raises(SessionBusyError, match=stored.id):
            async with store.claim_session(stored.id):
                pass


async def test_claiming_it_leaves_other_sessions_free() -> None:
    store = InMemorySessionStore()
    first, second = await open_stored(store), await open_stored(store)

    async with first.claim(), second.claim():
        pass


async def test_it_raises_if_the_session_is_gone() -> None:
    stored = StoredSession(InMemorySessionStore(), "missing")

    with pytest.raises(SessionNotFoundError, match="missing"):
        await stored.get_conversation()
    with pytest.raises(SessionNotFoundError, match="missing"):
        async with stored.claim():
            pass
