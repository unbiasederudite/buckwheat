"""Compactor through the whole stack with many settings: windows, thresholds, models."""

import asyncio
from typing import Any

import pytest

from buckwheat.exceptions import SessionBusyError, TurnFailedError
from e2e_support import make_agent, make_compactor, make_model, wait_until
from error_support import chain_text
from fakes import SUMMARY_INSTRUCTIONS, AgentSession, make_session, python_tool
from fuzz_support import SmartProvider, SmartProviders

TURNS = 12
PLAIN_TEXT = "tell me something about the number {n} please"  # about 12 tokens
OVERFLOW = "ContextWindowExceededError"


async def make_compacting_session(
    provider: SmartProvider,
    *,
    small: int,
    large: int | None = None,
    threshold: float = 0.8,
    keep: int = 1,
    summarizer_is_large: bool = False,
) -> AgentSession:
    small_model = make_model(provider.scripted, small)
    large_model = make_model(provider.scripted, large or small, "openai/gpt-4o")
    compactor = make_compactor(
        large_model if summarizer_is_large else small_model,
        threshold=threshold,
        keep_recent_turns=keep,
    )
    agent = make_agent(small_model, [python_tool("repeat")], compactor=compactor)
    return await make_session(agent)


async def stop(task: "asyncio.Task[Any]") -> None:
    """Cancel a Turn that a failed assertion left running, and wait until it is over."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def chat(session: AgentSession, count: int = TURNS) -> list[str]:
    """Send plain Turns; return the failures (empty when every Turn completed)."""
    failures = []
    for n in range(count):
        try:
            await session.run_turn(PLAIN_TEXT.format(n=n))
        except TurnFailedError as error:
            failures.append(chain_text(error))
    return failures


# --- the matrix: every combination of window, threshold and kept Turns ---

WINDOWS = [150, 400, 1500, 200_000]
THRESHOLDS = [0.01, 0.5, 0.8, 1.0]
KEEPS = [1, 2, 5, 50]


@pytest.mark.parametrize("keep", KEEPS)
@pytest.mark.parametrize("threshold", THRESHOLDS)
@pytest.mark.parametrize("window", WINDOWS)
async def test_every_combination_keeps_the_chat_valid_and_the_billing_exact(
    smart_provider: SmartProviders, window: int, threshold: float, keep: int
) -> None:
    provider = smart_provider(window, window)
    session = await make_compacting_session(provider, small=window, threshold=threshold, keep=keep)

    failures = await chat(session)
    spend = await session.get_spend()
    messages = await session.get_messages()

    # what a strict provider would refuse never happens
    assert provider.problems == []
    # every dollar and token the provider billed is on the Session, across compactions
    assert spend.input_tokens == sum(p for p, _ in provider.billed)
    assert spend.output_tokens == sum(c for _, c in provider.billed)
    # a Turn fails only by overflowing a window that the settings leave too little room in
    # (the other asserts pin whether any Turn may fail; with none, this holds for none)
    assert all(OVERFLOW in failure for failure in failures)
    if window == 200_000 or keep >= TURNS:
        assert provider.summary_requests == 0  # nothing to summarize: it fits, or all is recent
        assert len(messages) == 2 * (TURNS - len(failures))
    if window >= 1500 and threshold <= 0.8 and keep <= 2:
        assert failures == []  # the settings leave room: no Turn may fail
    if provider.summary_requests:
        compaction = (await session.get_conversation()).compaction
        assert compaction is not None
        assert compaction.summary is not None
        assert compaction.summary.text.startswith("<conversation_summary>\n")


async def test_a_threshold_of_one_never_summarizes_and_the_turns_fail_when_the_window_is_full(
    smart_provider: SmartProviders,
) -> None:
    provider = smart_provider(300, 300)
    session = await make_compacting_session(provider, small=300, threshold=1.0, keep=1)

    failures = await chat(session)

    # the context never counts as full before a request overflows: that is the setting's risk
    assert provider.summary_requests == 0
    assert failures
    assert all(OVERFLOW in failure for failure in failures)


# --- models and windows ---


async def test_a_model_the_library_does_not_know_needs_a_context_window(
    smart_provider: SmartProviders, caplog: pytest.LogCaptureFixture
) -> None:
    provider = smart_provider(1000, 1000)
    model = make_model(provider.scripted, litellm_id="openai/a-model-nobody-has-heard-of")
    session = await make_session(make_agent(model, compactor=make_compactor(model)))

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hello")

    assert str(caught.value) == "Cannot run turn"
    assert chain_text(caught.value) == (
        "TurnFailedError: Cannot run turn"
        " <- CompactorFailedError: Cannot compact conversation"
        " <- ValueError: Missing 'context_window': unknown for the Turn's Model"
    )
    assert "Missing 'context_window'" in caplog.text  # the reason is in the log's traceback
    assert await session.get_messages() == []
    assert provider.requests == []  # nothing was sent


async def test_a_summarizer_with_a_window_too_small_for_the_old_chat_fails_every_turn(
    smart_provider: SmartProviders,
) -> None:
    """Known limit: nothing checks that the summarizer's window holds what it must summarize."""
    provider = smart_provider(300, 60)
    session = await make_compacting_session(
        provider, small=300, large=60, summarizer_is_large=True, threshold=0.5
    )

    failures = await chat(session)

    assert failures
    assert all("CompactorFailedError: Cannot compact conversation" in f for f in failures)
    assert all(OVERFLOW in f for f in failures)
    # the Turns before the first compaction completed; none after it did, and nothing was lost
    done = TURNS - len(failures)
    assert len(await session.get_messages()) == 2 * done


async def test_a_summary_longer_than_what_it_replaces_still_works_but_summarizes_every_turn(
    smart_provider: SmartProviders,
) -> None:
    provider = smart_provider(1500, 1500, summary_text="verbose " * 200)  # about 400 tokens
    session = await make_compacting_session(provider, small=1500, threshold=0.1, keep=1)

    failures = await chat(session)

    assert provider.problems == []
    assert provider.summary_requests >= TURNS // 2  # the summary alone is over the threshold
    # (the summary requests and the billing below pin this scenario; failures may be none)
    assert all(OVERFLOW in failure for failure in failures)
    spend = await session.get_spend()
    assert spend.input_tokens == sum(p for p, _ in provider.billed)


# --- tools, concurrency and cancellation ---


async def test_old_tool_turns_are_summarized_as_text_and_the_next_request_is_valid(
    smart_provider: SmartProviders,
) -> None:
    provider = smart_provider(1500, 1500)
    session = await make_compacting_session(provider, small=1500, threshold=0.05, keep=1)
    await session.run_turn("use the tool <chain:2:20>")

    assert await chat(session, 4) == []

    assert provider.problems == []
    summary_request = next(
        r for r in provider.requests if r["messages"][0]["content"] == SUMMARY_INSTRUCTIONS
    )
    transcript = summary_request["messages"][1]["content"]
    assert "assistant called repeat(" in transcript
    assert "tool result [" in transcript
    assert "tools" not in summary_request


async def test_a_second_turn_during_a_compaction_is_refused_and_the_first_finishes(
    smart_provider: SmartProviders,
) -> None:
    provider = smart_provider(300, 300)
    session = await make_compacting_session(provider, small=300, threshold=0.3, keep=1)
    assert await chat(session, 3) == []
    summaries = provider.summary_requests
    provider.hold_summaries = True
    first = asyncio.create_task(session.run_turn("a fourth message please"))
    try:
        await wait_until(lambda: provider.summary_requests > summaries)

        with pytest.raises(SessionBusyError):
            await session.run_turn("meanwhile")
        provider.scripted.release()
        turn = await first

        assert turn.user_message.text == "a fourth message please"
    finally:
        await stop(first)


async def test_a_turn_cancelled_during_its_compaction_is_not_stored_and_the_next_one_works(
    smart_provider: SmartProviders,
) -> None:
    provider = smart_provider(300, 300)
    session = await make_compacting_session(provider, small=300, threshold=0.3, keep=1)
    assert await chat(session, 3) == []
    summaries = provider.summary_requests
    before = await session.get_messages()
    spend_before = await session.get_spend()
    turns_before = (await session.get_conversation()).turns
    provider.hold_summaries = True
    task = asyncio.create_task(session.run_turn("a fourth message please"))
    try:
        await wait_until(lambda: provider.summary_requests > summaries)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await stop(task)

    assert await session.get_messages() == before
    assert (await session.get_conversation()).turns == turns_before
    assert await session.get_spend() == spend_before  # the summary call in flight was not billed
    provider.scripted.release()
    turn = await session.run_turn("a fifth message please")
    assert turn.user_message.text == "a fifth message please"
