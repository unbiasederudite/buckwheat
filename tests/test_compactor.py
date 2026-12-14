"""Tests of `SummarizeCompactor`: its trigger and its summary."""

import pytest
from pydantic import ValidationError

from buckwheat.compactors.summarize import SummarizeCompactor
from buckwheat.conversation import Compaction, Conversation
from buckwheat.exceptions import ModelFailedError
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import CompletionRunner, Model
from buckwheat.turn import Turn
from fakes import (
    WORDS,
    by_model,
    failed_turn,
    fake_litellm,
    litellm_response,
    make_turn,
    without_ids,
)

# The input tokens of one summary call, as the fake LiteLLM response reports them.
SUMMARY_PROMPT_TOKENS = 7
SUMMARIZER = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "They met."})


def text(role: str, content: str) -> Message:
    return Message(role=role, parts=[TextPart(text=content)])  # type: ignore[arg-type]


def long_turns(count: int) -> list[Turn]:
    return [make_turn(f"{i} {WORDS}") for i in range(count)]


def make_compactor(**fields: object) -> SummarizeCompactor:
    fields = {"instructions": "Summarize.", "threshold": 0.8, "keep_recent_turns": 2, **fields}
    return SummarizeCompactor(model=SUMMARIZER, **fields)  # type: ignore[arg-type]


def with_context_size(turns: list[Turn], context_size: int | None) -> list[Turn]:
    """Give the Turns the context size: that of their last reply, whose output is 2 tokens."""
    if context_size is None:
        return [turn.model_copy(update={"model_calls": []}) for turn in turns]
    last = turns[-1]
    [call] = last.model_calls
    spend = call.spend.model_copy(update={"input_tokens": context_size - 2})
    sized = call.model_copy(update={"spend": spend})
    return [*turns[:-1], last.model_copy(update={"model_calls": [sized]})]


def should_compact(
    turns: list[Turn],
    context_size: int | None = 45,
    context_window: int | None = 50,
    **fields: object,
) -> bool:
    compactor = make_compactor(**fields)
    return compactor.should_compact(
        Conversation(turns=with_context_size(turns, context_size)), context_window=context_window
    )


async def compact(
    turns: list[Turn],
    summarizer: Model = SUMMARIZER,
    completion_runner: CompletionRunner | None = None,
    compaction: Compaction | None = None,
    **fields: object,
) -> Conversation:
    return await make_compactor(**fields).compact(
        Conversation(compaction=compaction, turns=turns),
        completion_runner=completion_runner or CompletionRunner(),
        model=summarizer,
    )


async def test_the_old_turns_become_a_compaction_whose_message_is_the_summary() -> None:
    turns = long_turns(4)

    result = await compact(turns, keep_recent_turns=2)

    assert result.compaction is not None
    assert result.compaction.summary is not None
    assert without_ids([result.compaction.summary]) == without_ids(
        [text("user", "<conversation_summary>\nThey met.\n</conversation_summary>")]
    )
    assert result.turns == turns[2:]


async def test_the_compaction_carries_the_summed_spend_of_the_turns_it_replaces() -> None:
    turns = long_turns(4)

    result = await compact(turns, keep_recent_turns=2)

    assert result.compaction is not None
    assert result.compaction.spend.input_tokens == 2
    assert result.compaction.spend.output_tokens == 4
    assert result.spend == Conversation(turns=turns).spend


async def test_a_second_compaction_adds_to_what_the_earlier_one_spent() -> None:
    first = await compact(long_turns(4), keep_recent_turns=2)

    second = await compact(
        [*first.turns, *long_turns(1)], compaction=first.compaction, keep_recent_turns=2
    )

    assert second.compaction is not None
    assert second.compaction.spend.input_tokens == 3
    assert second.turns == [first.turns[1], *long_turns(1)]


async def test_the_summarizer_gets_the_instructions_and_the_old_conversation_as_one_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("short"))
    call = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 2, "b": 3})
    tool_turn = make_turn("Add 2 and 3").model_copy(
        update={
            "response_messages": [
                Message(role="assistant", parts=[call]),
                Message(role="tool", parts=[ToolResultPart(tool_call_id="c1", text="5")]),
                Message(
                    role="tool", parts=[ToolResultPart(tool_call_id="c2", text="no", is_error=True)]
                ),
                text("assistant", "It is 5."),
            ]
        }
    )

    await compact(
        [tool_turn, *long_turns(2)],
        summarizer=Model(litellm_id="openai/gpt-4o"),
        keep_recent_turns=2,
        instructions="Summarize.",
    )

    [request] = requests
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["messages"][0]["content"] == "Summarize."
    assert request["messages"][1]["content"] == (
        "<conversation>\n"
        "user: Add 2 and 3\n"
        'assistant called add({"a":2,"b":3}) [c1]\n'
        "tool result [c1]: 5\n"
        "tool error [c2]: no\n"
        "assistant: It is 5.\n"
        "</conversation>\n\n"
        "Write the summary of the conversation above."
    )
    assert "tools" not in request


async def test_an_earlier_summary_leads_the_transcript_of_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("again"))
    earlier = Compaction(
        summary=text("user", "<conversation_summary>\nTHEY MET\n</conversation_summary>")
    )

    await compact(
        long_turns(3),
        compaction=earlier,
        summarizer=Model(litellm_id="openai/gpt-4o"),
        keep_recent_turns=2,
    )

    assert requests[0]["messages"][1]["content"].startswith(
        "<conversation>\nuser: <conversation_summary>\nTHEY MET\n</conversation_summary>\n"
    )


async def test_the_summary_call_is_recorded_for_the_model_that_made_it() -> None:
    completion_runner = CompletionRunner()

    await compact(long_turns(4), completion_runner=completion_runner, keep_recent_turns=2)

    assert list(by_model(completion_runner)) == ["gpt-4o"]


async def test_a_summary_that_was_cut_off_fails_but_the_ledger_keeps_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(
        monkeypatch,
        litellm_response(
            "half a summ", prompt_tokens=SUMMARY_PROMPT_TOKENS, finish_reason="length"
        ),
    )
    completion_runner = CompletionRunner()

    with pytest.raises(ModelFailedError, match="cut off by the token limit"):
        await compact(
            long_turns(4),
            summarizer=Model(litellm_id="openai/gpt-4o"),
            completion_runner=completion_runner,
            keep_recent_turns=2,
        )

    assert by_model(completion_runner)["gpt-4o"].input_tokens == SUMMARY_PROMPT_TOKENS


async def test_a_reply_without_text_fails_but_the_ledger_keeps_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_response(None, prompt_tokens=SUMMARY_PROMPT_TOKENS))
    completion_runner = CompletionRunner()

    with pytest.raises(ModelFailedError, match="no text"):
        await compact(
            long_turns(4),
            summarizer=Model(litellm_id="openai/gpt-4o"),
            completion_runner=completion_runner,
            keep_recent_turns=2,
        )

    assert by_model(completion_runner)["gpt-4o"].input_tokens == SUMMARY_PROMPT_TOKENS


def test_it_does_not_trigger_while_the_context_fits_the_window() -> None:
    assert not should_compact(long_turns(6), context_size=39, keep_recent_turns=2)
    assert should_compact(long_turns(6), context_size=40, keep_recent_turns=2)


def test_the_threshold_is_the_fraction_of_the_window_at_which_it_triggers() -> None:
    turns = long_turns(4)

    assert should_compact(turns, 50, 100, threshold=0.5, keep_recent_turns=2)
    assert not should_compact(turns, 50, 100, threshold=0.51, keep_recent_turns=2)


def test_it_does_not_trigger_while_the_context_size_is_unknown() -> None:
    assert not should_compact(long_turns(4), None, keep_recent_turns=2)


def test_it_does_not_trigger_while_only_the_recent_turns_exist() -> None:
    assert not should_compact(long_turns(2), keep_recent_turns=2)
    assert should_compact(long_turns(3), keep_recent_turns=2)
    assert not should_compact([failed_turn(make_turn("x")), *long_turns(2)], keep_recent_turns=2)


async def test_failed_turns_are_not_kept_as_recent_and_are_absorbed_with_their_spend() -> None:
    turns = [failed_turn(make_turn(f"0 {WORDS}")), *long_turns(3)]

    result = await compact(turns, keep_recent_turns=2)

    assert result.turns == turns[2:]
    assert result.compaction is not None
    assert result.compaction.spend.input_tokens == 2


async def test_a_failed_turn_is_not_part_of_the_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("short"))
    turns = [failed_turn(make_turn("FAILED ONE")), *long_turns(3)]

    await compact(turns, summarizer=Model(litellm_id="openai/gpt-4o"), keep_recent_turns=2)

    assert "FAILED ONE" not in requests[0]["messages"][1]["content"]
    assert requests[0]["messages"][1]["content"].startswith(f"<conversation>\nuser: 0 {WORDS}")


async def test_failed_turns_after_the_cut_stay_where_they_are() -> None:
    turns = [*long_turns(3), failed_turn(make_turn(f"3 {WORDS}"))]

    result = await compact(turns, keep_recent_turns=2)

    assert result.turns == turns[1:]


def test_an_unknown_context_window_is_refused() -> None:
    with pytest.raises(ValueError, match="Missing 'context_window'"):
        should_compact(long_turns(4), context_window=None)


@pytest.mark.parametrize(
    "fields",
    [
        {"threshold": 0},
        {"threshold": 1.5},
        {"threshold": float("nan")},
        {"keep_recent_turns": 0},
        {"keep_recent_turns": -1},
    ],
    ids=str,
)
def test_a_threshold_outside_zero_to_one_or_no_kept_turns_is_rejected(
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match=next(iter(fields))):
        make_compactor(**fields)


def test_a_threshold_of_one_and_one_kept_turn_are_accepted() -> None:
    compactor = make_compactor(threshold=1.0, keep_recent_turns=1)

    assert (compactor.threshold, compactor.keep_recent_turns) == (1.0, 1)
