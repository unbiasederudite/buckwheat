"""Tests of the `summarize` Compaction: its trigger and its summary."""

import pytest
from pydantic import ValidationError

from buckwheat.compaction.base import Compaction
from buckwheat.compaction.summarize import SummarizeCompaction
from buckwheat.exceptions import ConfigError, ModelFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message, TextPart, ToolCallPart, ToolResultPart
from buckwheat.model import Model
from buckwheat.turn import Turn
from fakes import fake_litellm, litellm_reply, make_turn, usages

WORDS = " ".join(["word"] * 15)
SUMMARIZER = Model(litellm_model_id="openai/gpt-4o", litellm_params={"mock_response": "They met."})


def text(role: str, content: str) -> Message:
    return Message(role=role, parts=[TextPart(text=content)])  # type: ignore[arg-type]


def long_turns(count: int) -> list[Turn]:
    return [make_turn(f"{i} {WORDS}") for i in range(count)]


def failed(turn: Turn) -> Turn:
    return turn.model_copy(update={"error_message": "boom", "response_messages": []})


def make_compaction(**fields: object) -> SummarizeCompaction:
    fields = {"instructions": "Summarize.", "threshold": 0.8, "keep_recent_turns": 2, **fields}
    return SummarizeCompaction(model_name="summarizer", **fields)  # type: ignore[arg-type]


def should_compact(
    turns: list[Turn],
    context_tokens: int | None = 45,
    context_window: int | None = 50,
    **fields: object,
) -> bool:
    compaction = make_compaction(**fields)
    return compaction.should_compact(
        turns, context_tokens=context_tokens, context_window=context_window
    )


async def compact(
    turns: list[Turn],
    summarizer: Model = SUMMARIZER,
    spend_ledger: SpendLedger | None = None,
    **fields: object,
) -> list[Turn]:
    return await make_compaction(**fields).compact(
        turns,
        model=summarizer,
        spend_ledger=spend_ledger or SpendLedger(),
    )


async def test_the_old_turns_become_one_turn_whose_message_is_the_summary() -> None:
    turns = long_turns(4)

    result = await compact(turns, keep_recent_turns=2)

    [summary, *kept] = result
    assert summary.user_message == text(
        "user", "<conversation_summary>\nThey met.\n</conversation_summary>"
    )
    assert summary.response_messages == []
    assert summary.error_message is None
    assert summary.requested_model_id == "openai/gpt-4o"
    assert [turn.user_message for turn in kept] == [turn.user_message for turn in turns[2:]]


async def test_the_summary_turn_has_no_turn_id_since_it_was_never_run() -> None:
    [summary, *_] = await compact(long_turns(4), keep_recent_turns=2)

    assert summary.turn_id is None


async def test_the_summary_turn_carries_the_summed_spend_of_the_turns_it_replaces() -> None:
    turns = long_turns(4)

    result = await compact(turns, keep_recent_turns=2)

    assert usages(result[0].spend)["test/small"].input_tokens == 2
    assert usages(result[0].spend)["test/small"].output_tokens == 4
    assert sum(turn.usage.input_tokens for turn in result) == 4
    assert sum(turn.usage.input_tokens for turn in turns) == 4


async def test_the_summarizer_gets_the_instructions_and_the_old_conversation_as_one_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("short"))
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
        summarizer=Model(litellm_model_id="openai/gpt-4o"),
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


async def test_an_earlier_summary_turn_is_summarized_like_any_other_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("again"))
    earlier = make_turn("<conversation_summary>\nTHEY MET\n</conversation_summary>").model_copy(
        update={"response_messages": []}
    )

    await compact(
        [earlier, *long_turns(3)],
        summarizer=Model(litellm_model_id="openai/gpt-4o"),
        keep_recent_turns=2,
    )

    assert requests[0]["messages"][1]["content"].startswith(
        "<conversation>\nuser: <conversation_summary>\nTHEY MET\n</conversation_summary>\n"
    )


async def test_the_call_is_recorded_in_the_ledger() -> None:
    spend_ledger = SpendLedger()

    await compact(long_turns(4), spend_ledger=spend_ledger, keep_recent_turns=2)

    assert list(usages(spend_ledger.spend)) == ["gpt-4o"]


async def test_a_summary_that_was_cut_off_fails_instead_of_replacing_the_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_reply("half a summ", finish_reason="length"))
    spend_ledger = SpendLedger()

    with pytest.raises(ModelFailedError, match="cut off by the token limit"):
        await compact(
            long_turns(4),
            summarizer=Model(litellm_model_id="openai/gpt-4o"),
            spend_ledger=spend_ledger,
            keep_recent_turns=2,
        )

    assert usages(spend_ledger.spend)["gpt-4o"].input_tokens == 7


async def test_a_reply_without_text_fails_but_the_ledger_keeps_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_litellm(monkeypatch, litellm_reply(None))
    spend_ledger = SpendLedger()

    with pytest.raises(ModelFailedError, match="no text"):
        await compact(
            long_turns(4),
            summarizer=Model(litellm_model_id="openai/gpt-4o"),
            spend_ledger=spend_ledger,
            keep_recent_turns=2,
        )

    assert usages(spend_ledger.spend)["gpt-4o"].input_tokens == 7


def test_it_does_not_trigger_while_the_context_fits_the_window() -> None:
    assert not should_compact(long_turns(6), context_tokens=39, keep_recent_turns=2)
    assert should_compact(long_turns(6), context_tokens=40, keep_recent_turns=2)


def test_the_threshold_is_the_fraction_of_the_window_at_which_it_triggers() -> None:
    turns = long_turns(4)

    assert should_compact(turns, 50, 100, threshold=0.5, keep_recent_turns=2)
    assert not should_compact(turns, 50, 100, threshold=0.51, keep_recent_turns=2)


def test_it_does_not_trigger_while_the_context_size_is_unknown() -> None:
    assert not should_compact(long_turns(4), None, keep_recent_turns=2)


def test_it_does_not_trigger_while_only_the_recent_turns_exist() -> None:
    assert not should_compact(long_turns(2), keep_recent_turns=2)
    assert not should_compact([failed(make_turn("x")), *long_turns(2)], keep_recent_turns=2)


async def test_failed_turns_are_not_kept_as_recent_and_are_absorbed_with_their_spend() -> None:
    turns = [failed(make_turn(f"0 {WORDS}")), *long_turns(3)]

    result = await compact(turns, keep_recent_turns=2)

    [summary, *kept] = result
    assert kept == turns[2:]
    assert usages(summary.spend)["test/small"].input_tokens == 2


async def test_a_failed_turn_is_not_part_of_the_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_reply("short"))
    turns = [failed(make_turn("FAILED ONE")), *long_turns(3)]

    await compact(turns, summarizer=Model(litellm_model_id="openai/gpt-4o"), keep_recent_turns=2)

    assert "FAILED ONE" not in requests[0]["messages"][1]["content"]
    assert requests[0]["messages"][1]["content"].startswith(f"<conversation>\nuser: 0 {WORDS}")


async def test_failed_turns_after_the_cut_stay_where_they_are() -> None:
    turns = [*long_turns(3), failed(make_turn(f"3 {WORDS}"))]

    result = await compact(turns, keep_recent_turns=2)

    assert result[1:] == turns[1:]


def test_the_size_of_the_window_decides() -> None:
    assert should_compact(long_turns(4), 45, 50, keep_recent_turns=2)
    assert not should_compact(long_turns(4), 45, 1_000_000, keep_recent_turns=2)


def test_an_unknown_context_window_is_a_configuration_error() -> None:
    with pytest.raises(ConfigError, match="Missing 'context_window'"):
        should_compact(long_turns(4), context_window=None)


@pytest.mark.parametrize(
    "fields", [{"threshold": 0}, {"threshold": 1.5}, {"keep_recent_turns": 0}], ids=str
)
def test_a_threshold_outside_zero_to_one_or_no_kept_turns_is_rejected(
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        make_compaction(**fields)


def test_the_summarize_type_is_found_by_name() -> None:
    entry = {
        "type": "summarize",
        "model_name": "small",
        "instructions": "Summarize.",
        "threshold": 0.8,
        "keep_recent_turns": 2,
    }

    assert isinstance(Compaction.build_plugin(entry), SummarizeCompaction)
