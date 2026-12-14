"""Edge cases of the model side, through the real LiteLLM and a scripted provider."""

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import Scripted, make_agent, make_model
from error_support import raises_because
from fakes import make_session
from scripted_provider import text_reply


@pytest.mark.parametrize(
    ("finish", "problem"),
    [("length", "cut off by the token limit"), ("content_filter", "withheld by the provider")],
)
async def test_an_unfinished_reply_fails_keeps_its_spend_and_leaves_the_session_usable(
    scripted: Scripted, finish: str, problem: str
) -> None:
    provider = scripted(
        text_reply("half", finish=finish, prompt_tokens=11, completion_tokens=5),
        text_reply("fine", prompt_tokens=20, completion_tokens=6),
    )
    session = await make_session(make_agent(make_model(provider)))

    with raises_because(TurnFailedError, f"Cannot read response: {problem}"):
        await session.run_turn("first")
    assert await session.get_messages() == []
    assert (await session.get_conversation()).context_size is None
    second = await session.run_turn("second")

    [failed, ok] = (await session.get_conversation()).turns
    assert failed.response_messages == []
    assert (failed.spend.input_tokens, failed.spend.output_tokens) == (11, 5)
    assert second.response_messages[0].text == "fine"
    assert ok.response_messages
    assert await session.get_spend() == failed.spend + ok.spend
    assert (await session.get_conversation()).context_size == 26
    assert [m["role"] for m in provider.requests[1]["messages"]] == ["system", "user"]


async def test_a_slow_provider_fails_the_turn_without_spend_and_the_next_turn_works(
    scripted: Scripted,
) -> None:
    provider = scripted(text_reply("too late", hold=True), text_reply("on time"))
    session = await make_session(make_agent(make_model(provider, timeout=1.0)))

    with raises_because(TurnFailedError, "Timeout"):
        await session.run_turn("slow")
    turn = await session.run_turn("fast")

    [stored] = (await session.get_conversation()).turns  # the slow one is not kept
    assert stored.id == turn.id
    assert turn.response_messages[0].text == "on time"
    assert await session.get_spend() == turn.spend
