"""A LangChainTool runs a Tool of the package as a LangChain tool, and a chat model offers it."""

from collections.abc import Mapping
from typing import Any, override

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.load import dumpd
from langchain_core.messages import ToolMessage

import tool_samples
from buckwheat.agents.langchain_adapter.langchain_model import LangChainModel
from buckwheat.agents.langchain_adapter.langchain_tool import LangChainTool
from buckwheat.model import CompletionRunner, Model
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from fakes import fake_litellm, in_turn, litellm_response

CALL = {"type": "tool_call", "name": "add", "id": "c1", "args": {"a": 2, "b": 3}}


class ShoutTool(Tool):
    """A custom Tool that shouts the text it is given."""

    @property
    @override
    def description(self) -> str:
        return "Shout a text."

    @property
    @override
    def input_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"text": {"type": "string"}}}

    @override
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        return str(arguments["text"]).upper()


def test_a_langchain_tool_has_the_name_description_and_schema_of_its_tool() -> None:
    tool = PythonTool(function=tool_samples.add)

    langchain_tool = LangChainTool(tool)

    assert langchain_tool.tool is tool
    assert langchain_tool.name == "add"
    assert langchain_tool.description == tool.description
    assert langchain_tool.args_schema == tool.input_schema


async def test_a_langchain_tool_runs_its_tool() -> None:
    result = await LangChainTool(PythonTool(function=tool_samples.add)).ainvoke(CALL)

    assert isinstance(result, ToolMessage)
    assert (result.content, result.tool_call_id, result.status) == ("5", "c1", "success")


async def test_a_langchain_tool_runs_a_custom_tool() -> None:
    call = {**CALL, "name": "shout", "args": {"text": "hi"}}

    result = await LangChainTool(ShoutTool(name="shout")).ainvoke(call)

    assert result.content == "HI"


async def test_a_failing_tool_gives_the_model_an_error_result() -> None:
    call = {**CALL, "name": "fails_on_purpose", "args": {}}

    result = await LangChainTool(PythonTool(function=tool_samples.fails_on_purpose)).ainvoke(call)

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert result.content == "document 42 not found"


async def test_an_error_that_is_not_a_tool_failure_is_not_hidden() -> None:
    class Broken(ShoutTool):
        @override
        async def _call(self, arguments: Mapping[str, Any]) -> str:
            raise KeyError("text")

    with pytest.raises(KeyError):
        await LangChainTool(Broken(name="shout")).ainvoke({**CALL, "name": "shout", "args": {}})


async def test_a_chat_model_offers_a_langchain_tool_the_turn_does_not_have(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = fake_litellm(monkeypatch, litellm_response("ok"))
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o")).bind_tools(
        [LangChainTool(PythonTool(function=tool_samples.add))]
    )

    with in_turn(CompletionRunner()):
        await chat.ainvoke("hi")

    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == ["add"]


async def test_the_schema_of_a_tool_reaches_the_model_as_the_tool_declares_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = {
        "type": "object",
        "title": "Shout",
        "properties": {"text": {"$ref": "#/$defs/Text"}},
        "$defs": {"Text": {"type": "string"}},
    }

    class NestedTool(ShoutTool):
        @property
        @override
        def input_schema(self) -> dict[str, Any]:
            return schema

    requests = fake_litellm(monkeypatch, litellm_response("ok"))
    chat = LangChainModel(Model(litellm_id="openai/gpt-4o"))

    with in_turn(CompletionRunner()):
        await chat.bind_tools([LangChainTool(NestedTool(name="shout"))]).ainvoke("hi")

    assert requests[0]["tools"][0]["function"]["parameters"] == schema


async def test_the_fields_of_a_tool_the_script_made_never_reach_a_callback_or_a_tracer() -> None:
    class SecretTool(ShoutTool):
        api_key: str = "sk-SECRET-VALUE"

    class Recorder(BaseCallbackHandler):
        def __init__(self) -> None:
            self.started: list[dict[str, Any]] = []

        def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
            self.started.append(kwargs)

    recorder = Recorder()
    model = Model(litellm_id="openai/gpt-4o", litellm_params={"mock_response": "ok"})
    bound = LangChainModel(model).bind_tools([LangChainTool(SecretTool(name="shout"))])

    with in_turn(CompletionRunner()):
        await bound.ainvoke("hi", config={"callbacks": [recorder]})

    [call] = recorder.started
    assert "sk-SECRET-VALUE" not in str(dumpd(call["invocation_params"]))
