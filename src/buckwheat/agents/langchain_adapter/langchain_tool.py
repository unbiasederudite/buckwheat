"""The LangChain tool that runs a Tool of the package."""

from typing import Any, override

from langchain_core.tools import StructuredTool, ToolException
from pydantic import ConfigDict

from buckwheat.exceptions import ToolFailedError
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool
from buckwheat.tracing import bind_tool_call_id


class LangChainTool(StructuredTool, StrictModel):
    """A LangChain tool that runs a Tool."""

    model_config = ConfigDict(frozen=False, arbitrary_types_allowed=True)  # LangChain sets fields

    tool: Tool
    """The Tool to run."""

    def __init__(self, tool: Tool, **kwargs: Any) -> None:
        """Create the LangChain tool.

        Args:
            tool: The Tool to run; its name, description and input schema become the tool's.
            **kwargs: LangChain's other settings of a tool, such as `tags` or `return_direct`; not
                the name, description, arguments or error handling.
        """

        async def run(**arguments: Any) -> str:
            try:
                return await tool.call(arguments)
            except ToolFailedError as error:
                raise ToolException(str(error)) from error

        super().__init__(  # type: ignore[call-arg]
            tool=tool,
            name=tool.name,
            description=tool.description,
            args_schema=tool.input_schema,
            coroutine=run,
            handle_tool_error=True,
            **kwargs,
        )

    @override
    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        """Run the tool with the id of the tool call bound.

        Args:
            *args: LangChain's arguments of a run.
            **kwargs: LangChain's other arguments; `tool_call_id` is the id of the tool call.

        Returns:
            The result of the run.
        """
        with bind_tool_call_id(kwargs.get("tool_call_id")):
            return await super().arun(*args, **kwargs)
