"""The public API: what `from buckwheat import ...` offers, which is all that is supported."""

import ast
import pkgutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import buckwheat
from e2e_support import make_config, session_from_config
from scripted_provider import ScriptedProvider, text_reply, tool_reply

PUBLIC_NAMES = {
    # load a config and chat
    "Config",
    "Session",
    "Harness",
    "Conversation",
    "build_harness",
    "load_config",
    # read what happened
    "Message",
    "ModelCall",
    "MessagePart",
    "Spend",
    "TextPart",
    "ToolCallPart",
    "ToolResultPart",
    "Turn",
    # handle errors
    "AgentError",
    "AgentFailedError",
    "CompactorFailedError",
    "ConfigError",
    "ModelFailedError",
    "NotAllowedError",
    "SessionBusyError",
    "SessionNotFoundError",
    "ToolFailedError",
    "TurnFailedError",
    # write plugins
    "Agent",
    "Compactor",
    "SessionStore",
    "Compaction",
    "Model",
    "Completion",
    "CompletionRequest",
    "CompletionRunner",
    "Plugin",
    "PluginRegistry",
    "Tool",
    # print the logs
    "JsonFormatter",
    "TextFormatter",
}
MODULES = [info.name for info in pkgutil.walk_packages(buckwheat.__path__, "buckwheat.")]


def test_the_package_exports_the_public_names_and_no_others() -> None:
    assert set(buckwheat.__all__) == PUBLIC_NAMES
    assert len(buckwheat.__all__) == len(PUBLIC_NAMES)  # none twice
    assert all(hasattr(buckwheat, name) for name in buckwheat.__all__)


def run_python(code: str) -> int:
    return subprocess.run([sys.executable, "-c", code], check=False).returncode  # noqa: S603


def test_importing_the_package_loads_no_heavy_or_optional_library() -> None:
    check = "{'litellm', 'langgraph', 'langchain_core'} & set(sys.modules)"

    assert run_python(f"import sys, buckwheat; sys.exit(bool({check}))") == 0


@pytest.mark.parametrize("module", MODULES)
def test_each_module_can_be_the_first_one_imported(module: str) -> None:
    # `buckwheat` imports its modules in turn: none may need one that is only half imported.
    assert run_python(f"import {module}") == 0


def test_the_sample_plugins_import_only_the_public_names() -> None:
    tree = ast.parse(
        (Path(__file__).parent.parent / "examples" / "custom_plugins" / "plugins.py").read_text()
    )

    ours = [
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and str(node.module).startswith("buckwheat")
    ]
    assert ours == ["buckwheat"]


async def test_plugins_written_with_the_public_names_run_a_conversation(
    tmp_path: Path, scripted: Callable[..., ScriptedProvider]
) -> None:
    provider = scripted(
        tool_reply(("c1", "shout", '{"word": "hi"}')),
        text_reply("one"),
        text_reply("two"),
        text_reply("three"),
    )
    config = make_config(
        provider,
        agents={
            "assistant": {
                "type": "examples.custom_plugins.plugins:ToolLoopAgent",
                "instructions": "Answer briefly.",
                "model": "small",
                "tools": ["shout"],
            }
        },
        compactor={"type": "examples.custom_plugins.plugins:KeepLastTurn"},
    )
    config["session_store"] = {"type": "examples.custom_plugins.plugins:DictSessionStore"}
    config["tools"] = {"shout": {"type": "examples.custom_plugins.plugins:ShoutTool"}}
    session = await session_from_config(tmp_path, config, "assistant")

    first = await session.run_turn("shout hi")
    second = await session.run_turn("again")
    third = await session.run_turn("once more")  # the first Turn is compacted away before it

    spent = first.spend + second.spend + third.spend
    assert await session.get_spend() == spent

    assert [m.text for m in first.response_messages if m.role == "assistant"][-1] == "one"
    assert isinstance(first.response_messages[1].parts[0], buckwheat.ToolResultPart)
    assert first.response_messages[1].parts[0].text == "HI"
    assert [m.text for m in await session.get_messages() if m.role == "user"] == [
        "again",
        "once more",
    ]


async def test_the_sample_agent_gives_the_model_tool_errors_instead_of_failing_the_turn(
    tmp_path: Path, scripted: Callable[..., ScriptedProvider]
) -> None:
    provider = scripted(
        tool_reply(("c1", "shout", "{}"), ("c2", "unknown", "{}")),
        text_reply("Sorry."),
    )
    config = make_config(
        provider,
        agents={
            "assistant": {
                "type": "examples.custom_plugins.plugins:ToolLoopAgent",
                "instructions": "Answer briefly.",
                "model": "small",
                "tools": ["shout"],
            }
        },
    )
    config["tools"] = {"shout": {"type": "examples.custom_plugins.plugins:ShoutTool"}}
    session = await session_from_config(tmp_path, config, "assistant")

    turn = await session.run_turn("shout")

    results = turn.response_messages[1].parts
    assert [
        (r.tool_call_id, r.is_error) for r in results if isinstance(r, buckwheat.ToolResultPart)
    ] == [
        ("c1", True),
        ("c2", True),
    ]
    assert turn.response_messages[-1].text == "Sorry."
