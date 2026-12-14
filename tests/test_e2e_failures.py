"""End to end: the errors a provider answers with, as LiteLLM maps them."""

import pytest

from buckwheat.exceptions import TurnFailedError
from e2e_support import Scripted, make_agent, make_model
from error_support import raises_because
from fakes import make_session
from scripted_provider import Reply, error_reply, text_reply


@pytest.mark.parametrize(
    ("reply", "error_type"),
    [
        (error_reply(429), "RateLimitError"),
        (Reply(raw=b"<html>not json</html>"), "InternalServerError"),
    ],
    ids=["http_error", "html_body"],
)
async def test_a_provider_error_fails_the_turn_and_leaves_the_session_usable(
    scripted: Scripted, reply: Reply, error_type: str
) -> None:
    provider = scripted(reply, text_reply("recovered"))
    session = await make_session(make_agent(make_model(provider)))

    with raises_because(TurnFailedError, error_type):
        await session.run_turn("first")
    recovered = await session.run_turn("second")

    assert recovered.response_messages[0].text == "recovered"
    [ok] = (await session.get_conversation()).turns  # no model replied to "first"
    assert [m["content"] for m in provider.requests[1]["messages"]] == [
        "Answer briefly.",
        "second",
    ]
    assert await session.get_messages() == [ok.user_message, *ok.response_messages]
