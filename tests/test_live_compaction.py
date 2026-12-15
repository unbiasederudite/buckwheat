"""Real calls: compaction with good settings, end to end; opt-in with `make live`."""

import examples.quick_start.tools

from buckwheat.tools.python import PythonTool
from e2e_support import make_compactor
from fakes import AgentSession
from live_support import LIVE, SMALL, live_session, tool_calls

pytestmark = LIVE

FACTS = "My name is Ada, I live in Lviv and my lucky number is 42. Reply with: ok."
RECALL = (
    "Using only what I told you: my name, my city and my lucky number? "
    "Answer in one short sentence that includes all three."
)
TAG = "<conversation_summary>\n"


async def session_with(window: int | None = 150, tools: bool = False) -> AgentSession:
    model = SMALL.model_copy(update={"context_window": window})
    compactor = make_compactor(
        model, model_params={"temperature": 0, "max_tokens": 300}, threshold=0.5
    )
    tool = PythonTool(function=examples.quick_start.tools.current_time, max_result_chars=2000)
    return await live_session(
        [tool] if tools else [], model, max_model_calls=6, compactor=compactor
    )


async def filler(session: AgentSession, words: list[str]) -> list[str]:
    """Send trivial Turns; return the first message of the context after each of them."""
    firsts = []
    for word in words:
        await session.run_turn(f"Reply with the single word: {word}.")
        firsts.append((await session.get_conversation()).context[0].text)
    return firsts


def recalled(text: str) -> list[bool]:
    return [word in text for word in ("Ada", "Lviv", "42")]


async def test_three_facts_survive_several_compactions() -> None:
    session = await session_with()
    await session.run_turn(FACTS)

    firsts = await filler(session, ["one", "two", "three", "four", "five", "six"])
    turn = await session.run_turn(RECALL)

    assert len({f for f in firsts if f.startswith(TAG)}) >= 3  # it was summarized again and again
    assert recalled(turn.response_messages[-1].text) == [True, True, True]


async def test_tool_results_are_remembered_through_a_summary() -> None:
    session = await session_with(window=200, tools=True)
    added = await session.run_turn("Use the current_time tool for UTC, then reply with: done.")
    assert "current_time" in [call.tool_name for call in tool_calls(added)]

    firsts = await filler(session, ["one", "two", "three", "four"])
    turn = await session.run_turn("Which tool did you call earlier? Answer with its name only.")

    assert any(f.startswith(TAG) for f in firsts)
    assert "current_time" in turn.response_messages[-1].text
