"""Real calls to a model provider through whole Agents and Tools; opt-in with `make live`."""

from buckwheat.exceptions import TurnFailedError
from error_support import raises_because
from fakes import by_model, python_tool
from live_support import BAD_KEY, LIVE, PARAMS, live_session, tool_calls, tool_results

pytestmark = LIVE


async def test_the_model_picks_the_right_tool_among_several() -> None:
    session = await live_session()

    turn = await session.run_turn("Greet Ada using a tool.")

    assert [(call.tool_name, call.arguments) for call in tool_calls(turn)] == [
        ("greet", {"name": "Ada"})
    ]
    assert [result.text for result in tool_results(turn)] == ["Hello, Ada"]
    assert "Ada" in turn.response_messages[-1].text


async def test_dependent_tool_calls_run_in_sequence_within_one_turn() -> None:
    session = await live_session()

    turn = await session.run_turn(
        "Use the add tool to add 2 and 3, then use the add tool again to add 10 to that "
        "result. Answer with just the number."
    )

    assert len(tool_calls(turn)) >= 2
    assert tool_calls(turn)[0].arguments == {"a": 2, "b": 3}
    assert {"5", "15"} <= {result.text for result in tool_results(turn)}
    assert "15" in turn.response_messages[-1].text


async def test_parallel_tool_calls_all_run_and_the_answer_uses_them() -> None:
    session = await live_session()

    turn = await session.run_turn(
        "Use the add tool for 1+2 and for 3+4 in the same step. "
        "Reply with the two sums separated by a comma."
    )

    assert {"3", "7"} <= {result.text for result in tool_results(turn)}
    assert len(tool_calls(turn)) >= 2
    final = turn.response_messages[-1].text
    assert "3" in final
    assert "7" in final


async def test_a_failing_tool_is_reported_to_the_model_without_leaking_its_message() -> None:
    session = await live_session([python_tool("leaks_secret")])

    turn = await session.run_turn("Call the leaks_secret tool, then say whether it worked.")

    assert turn.response_messages
    [result] = tool_results(turn)
    assert result.is_error
    assert result.text == "Cannot run tool"
    assert "hunter2" not in turn.model_dump_json()
    assert turn.response_messages[-1].text.strip()


async def test_a_tool_exchange_is_remembered_by_the_next_turn() -> None:
    session = await live_session()
    await session.run_turn("Use the add tool to add 2 and 3.")

    turn = await session.run_turn("What number did the tool return? Answer with the number only.")

    assert "5" in turn.response_messages[-1].text


async def test_the_spend_of_a_tool_loop_is_counted_and_adds_up_in_the_session() -> None:
    session = await live_session()

    first = await session.run_turn("Use the add tool to add 2 and 3. Answer with the number.")
    second = await session.run_turn("Now greet Ada with the greet tool.")

    for turn in (first, second):
        [model_id] = by_model(turn)
        assert model_id.startswith("gpt-4o-mini")
        assert turn.spend.input_tokens > 0
        assert turn.spend.output_tokens > 0
        assert turn.spend.cost_usd is not None
        assert turn.spend.cost_usd > 0
    assert await session.get_spend() == first.spend + second.spend
    assert second.spend.input_tokens > first.spend.input_tokens  # the conversation grew


async def test_a_cut_off_tool_call_fails_the_turn_but_keeps_what_it_cost() -> None:
    session = await live_session([python_tool("greet")], model_params={**PARAMS, "max_tokens": 12})

    with raises_because(TurnFailedError, "Cannot read response: cut off by the token limit"):
        await session.run_turn("Use the greet tool for Ada.")

    [failed] = (await session.get_conversation()).turns
    assert failed.response_messages == []
    [spend] = by_model(failed).values()
    assert spend.input_tokens > 0
    assert spend.output_tokens > 0
    assert spend.cost_usd is not None
    assert spend.cost_usd > 0
    assert await session.get_messages() == []


async def test_a_rejected_api_key_fails_the_turn_and_the_session_goes_on() -> None:
    session = await live_session([])

    with raises_because(TurnFailedError, "AuthenticationError"):
        await session.run_turn("hi", model=BAD_KEY)
    turn = await session.run_turn("Reply with the single word: pong.")

    [ok] = (await session.get_conversation()).turns  # no model replied to "hi"
    assert ok.id == turn.id
    assert turn.response_messages[0].text.strip()
    assert await session.get_messages() == [turn.user_message, *turn.response_messages]
