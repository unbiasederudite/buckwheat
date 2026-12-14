"""A StoredSession is one Session as the store holds it: its id, its Conversation and its claim."""

import pytest

from buckwheat.conversation import Conversation
from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session.stored_session import StoredSession
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import make_turn


async def make_stored(store: InMemorySessionStore) -> StoredSession:
    return StoredSession(store, await store.create_session())


async def test_a_session_that_is_gone_cannot_be_read_added_to_replaced_or_claimed() -> None:
    stored = StoredSession(InMemorySessionStore(), "missing")

    with pytest.raises(SessionNotFoundError, match="missing"):
        await stored.add_turn(make_turn("one"))
    with pytest.raises(SessionNotFoundError, match="missing"):
        await stored.set_conversation(Conversation())
    with pytest.raises(SessionNotFoundError, match="missing"):
        await stored.get_conversation()
    with pytest.raises(SessionNotFoundError, match="missing"):
        async with stored.claim():
            pass


async def test_it_touches_only_its_own_session() -> None:
    store = InMemorySessionStore()
    first, second = await make_stored(store), await make_stored(store)

    await first.add_turn(make_turn("one"))

    assert (await second.get_conversation()).turns == []


async def test_claiming_it_claims_its_session_in_the_store() -> None:
    store = InMemorySessionStore()
    stored = await make_stored(store)

    async with stored.claim():
        with pytest.raises(SessionBusyError, match=stored.id):
            async with store.claim_session(stored.id):
                pass


async def test_claiming_it_leaves_other_sessions_free() -> None:
    store = InMemorySessionStore()
    first, second = await make_stored(store), await make_stored(store)

    async with first.claim(), second.claim():
        pass
