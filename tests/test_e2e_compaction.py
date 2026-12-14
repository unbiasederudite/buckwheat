"""End to end: long conversations are compacted through the real LiteLLM, scripted provider."""

from typing import Any

from e2e_support import Scripted, make_agent, make_compactor, make_model
from fakes import SUMMARY_INSTRUCTIONS, WORDS, AgentSession, make_session, python_tool
from scripted_provider import ScriptedProvider, text_reply, tool_reply


def summarizer_requests(provider: ScriptedProvider) -> list[dict[str, Any]]:
    return [r for r in provider.requests if r["messages"][0]["content"] == SUMMARY_INSTRUCTIONS]


async def make_compacting_session(provider: ScriptedProvider) -> AgentSession:
    model = make_model(provider, context_window=60)
    return await make_session(make_agent(model, compactor=make_compactor(model)))


async def test_the_third_turn_summarizes_the_first_through_a_separate_model_call(
    scripted: Scripted,
) -> None:
    provider = scripted(
        text_reply("answer 1"),
        text_reply("answer 2", prompt_tokens=50),
        text_reply("They counted words.", prompt_tokens=100, completion_tokens=10),
        text_reply("answer 3", prompt_tokens=7, completion_tokens=3),
    )
    session = await make_compacting_session(provider)

    await session.run_turn(f"first {WORDS}")
    await session.run_turn(f"second {WORDS}")
    before = await session.get_spend()
    turn = await session.run_turn(f"third {WORDS}")

    summarizer, agent = provider.requests[2:]
    assert [m["role"] for m in summarizer["messages"]] == ["system", "user"]
    assert summarizer["messages"][0]["content"] == SUMMARY_INSTRUCTIONS
    assert summarizer["messages"][1]["content"] == (
        f"<conversation>\nuser: first {WORDS}\nassistant: answer 1\n</conversation>\n\n"
        "Write the summary of the conversation above."
    )
    assert "tools" not in summarizer
    assert [(m["role"], m["content"]) for m in agent["messages"]][1:] == [
        # the summary and the next question reach the provider as one user message
        (
            "user",
            "<conversation_summary>\nThey counted words.\n</conversation_summary>"
            f"\n\nsecond {WORDS}",
        ),
        ("assistant", "answer 2"),
        ("user", f"third {WORDS}"),
    ]
    assert turn.response_messages[0].text == "answer 3"
    assert (turn.spend.input_tokens, turn.spend.output_tokens) == (107, 13)
    assert await session.get_spend() == before + turn.spend  # the summarized Turn's spend is kept


async def test_the_summarizer_is_shown_capped_and_timed_out_tool_results_as_they_were_stored(
    scripted: Scripted,
) -> None:
    provider = scripted(
        tool_reply(
            ("c1", "repeat", '{"text": "ab", "times": 50}'),
            ("c2", "sleep_async", '{"seconds": 5}'),
        ),
        text_reply("Done.", prompt_tokens=30),
        text_reply("Second.", prompt_tokens=50),
        text_reply("SUMMARY"),
        text_reply("Third."),
    )
    model = make_model(provider, context_window=60)
    tools = [python_tool("repeat", max_result_chars=10), python_tool("sleep_async", timeout=0.1)]
    session = await make_session(make_agent(model, tools, compactor=make_compactor(model)))
    await session.run_turn("Run both")
    await session.run_turn("Again")

    await session.run_turn("Third")

    [request] = summarizer_requests(provider)
    transcript = request["messages"][1]["content"]
    assert 'assistant called repeat({"text":"ab","times":50}) [c1]' in transcript
    assert "tool result [c1]: ababababab\n[truncated: showing 10 of 100 characters]" in transcript
    assert "tool error [c2]: Cannot run tool: timed out after 0.1 seconds" in transcript
