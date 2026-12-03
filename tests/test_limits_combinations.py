"""The limits together: the call limit, the result cap and compaction, with tool loops."""

from pathlib import Path
from typing import Any

import pytest

from buckwheat.exceptions import NotAllowedError, TurnFailedError
from e2e_support import TOOL_LOOP, build_manager, make_config, tool_agent
from fakes import SUMMARY_INSTRUCTIONS
from fuzz_support import provider_for

pytestmark = pytest.mark.usefixtures("fake_api_key")

RESULT_CHARS = 40  # each tool result of the scripted provider holds this many characters
MARKER = "[truncated"


@pytest.mark.parametrize("compacting", [False, True], ids=["no-summary", "summary-first"])
@pytest.mark.parametrize("cap", [None, 10], ids=["uncapped", "cap10"])
@pytest.mark.parametrize("rounds", [0, 1, 2, 3])
@pytest.mark.parametrize("max_calls", [None, 1, 2, 3, 4])
async def test_the_call_limit_the_result_cap_and_a_summary_do_not_disturb_each_other(
    tmp_path: Path, max_calls: int | None, rounds: int, cap: int | None, compacting: bool
) -> None:
    window = 300 if compacting else 100_000
    provider = provider_for(window, window)
    try:
        agent: dict[str, Any] = tool_agent(["repeat"], TOOL_LOOP)
        if max_calls is not None:
            agent["max_model_calls"] = max_calls
        compaction = {
            "type": "summarize",
            "model_name": "small",
            "instructions": SUMMARY_INSTRUCTIONS,
            "threshold": 0.2,
            "keep_recent_turns": 1,
        }
        fields = {} if cap is None else {"repeat": {"max_result_chars": cap}}
        config = make_config(
            provider.scripted,
            agents={"assistant": agent},
            compaction=compaction,
            tool_fields=fields,
        )
        config["models"]["small"]["context_window"] = window
        session = await build_manager(tmp_path, config).create_session("assistant")
        for n in range(3):
            await session.send_turn(f"tell me something about the number {n} please")
        summaries_before = provider.summary_requests
        agent_calls_before = len(provider.requests) - summaries_before
        calls_needed = rounds + 1

        text = f"go on with the tools <chain:{rounds}:{RESULT_CHARS // 2}>"
        failure = ""
        try:
            await session.send_turn(text)
        except TurnFailedError as error:
            failure = str(error)

        summaries = provider.summary_requests - summaries_before
        agent_calls = len(provider.requests) - provider.summary_requests - agent_calls_before
        too_many = max_calls is not None and calls_needed > max_calls
        # the summary is never counted against the Agent's calls
        assert summaries == (1 if compacting else 0)
        if too_many:
            assert max_calls is not None
            assert f"{max_calls} calls made in this Turn, the limit is {max_calls}" in failure
            assert agent_calls == max_calls
        else:
            assert failure == ""
            assert agent_calls == calls_needed
        # what a strict provider would refuse never happens, and the billing is exact
        assert provider.problems == []
        usage = await session.usage()
        assert usage.input_tokens == sum(p for p, _ in provider.billed)
        assert usage.output_tokens == sum(c for _, c in provider.billed)
        # a tool result is cut when it is over the cap, with the marker, and not otherwise
        sent = [
            m["content"] for r in provider.requests for m in r["messages"] if m["role"] == "tool"
        ]
        assert all((MARKER in c) == (cap is not None and cap < RESULT_CHARS) for c in sent)
        assert all(len(c) <= (cap or RESULT_CHARS) + 60 for c in sent)
        # a failed Turn's message is not in the history
        history_text = [m.text for m in await session.history()]
        assert (text in history_text) == (not too_many)
    finally:
        provider.close()


@pytest.mark.parametrize("message_cap", [None, 30])
async def test_a_message_over_the_cap_is_refused_while_a_summary_is_due(
    tmp_path: Path, message_cap: int | None
) -> None:
    provider = provider_for(300, 300)
    try:
        config = make_config(
            provider.scripted,
            agents={"assistant": tool_agent(["repeat"], TOOL_LOOP)},
            compaction={
                "type": "summarize",
                "model_name": "small",
                "instructions": SUMMARY_INSTRUCTIONS,
                "threshold": 0.2,
                "keep_recent_turns": 1,
            },
            limits={} if message_cap is None else {"max_user_message_chars": message_cap},
        )
        config["models"]["small"]["context_window"] = 300
        session = await build_manager(tmp_path, config).create_session("assistant")
        for n in range(3):
            await session.send_turn(f"about number {n}")
        requests_before = len(provider.requests)

        long = "x" * 31
        if message_cap is None:
            await session.send_turn(long)
            assert len(provider.requests) > requests_before
        else:
            with pytest.raises(NotAllowedError, match="31 characters, the limit is 30"):
                await session.send_turn(long)
            # refused before anything ran: not even the summary was asked for
            assert len(provider.requests) == requests_before
    finally:
        provider.close()
