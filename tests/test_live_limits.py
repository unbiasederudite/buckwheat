"""Real calls: the tool limits and the call limit; opt-in with `make live`."""

from buckwheat.exceptions import TurnFailedError
from error_support import chain_text
from fakes import python_tool
from live_support import LIVE, live_session, tool_results

pytestmark = LIVE


async def test_a_real_model_is_told_that_a_tool_result_was_cut() -> None:
    session = await live_session([python_tool("repeat", max_result_chars=20)])

    turn = await session.run_turn(
        "Call the repeat tool with text 'ab' and times 100. Then say whether its result was "
        "truncated, answering only 'yes' or 'no'."
    )

    [first, *_] = tool_results(turn)  # a model may try again with a smaller request
    assert first.text == "ab" * 10 + "\n[truncated: showing 20 of 200 characters]"
    assert "yes" in turn.response_messages[-1].text.lower()


async def test_a_real_model_sees_a_tool_timeout_as_an_error_and_the_turn_finishes() -> None:
    session = await live_session([python_tool("sleep_async", timeout=0.2)])

    turn = await session.run_turn(
        "Call the sleep_async tool with seconds 5. Then say 'worked' if it returned a result "
        "or 'failed' if it returned an error. One word."
    )

    # A real model tries the failing tool several times before it gives up.
    outcomes = tool_results(turn)
    assert outcomes
    assert all(r.is_error for r in outcomes)
    assert {r.text for r in outcomes} == {
        "Cannot run tool: timed out after 0.2 seconds ('timeout')"
    }
    assert "failed" in turn.response_messages[-1].text.lower()


async def test_the_call_limit_stops_a_real_model_that_keeps_retrying_a_failing_tool() -> None:
    session = await live_session([python_tool("sleep_async", timeout=0.1)], max_model_calls=3)

    outcome = None
    message = ""
    try:
        outcome = await session.run_turn(
            "Call the sleep_async tool with seconds 5. If it fails, call it again. "
            "Keep trying until it returns a result; never give up."
        )
    except TurnFailedError as error:
        message = chain_text(error)
    if outcome is None:
        assert "Cannot call model: 3 calls made, the limit is 3" in message
        [failed] = (await session.get_conversation()).turns
        assert failed.spend.input_tokens > 0
        assert await session.get_messages() == []
    else:  # the model gave up by itself before the limit: no call went over it
        assert all(result.is_error for result in tool_results(outcome))
        assert len(outcome.model_calls) <= 3
