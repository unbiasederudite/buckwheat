"""The LangChain tool that runs a Tool of the package."""

from typing import Any

from langchain_core.tools import StructuredTool, ToolException
from pydantic import ConfigDict

from buckwheat.exceptions import ToolFailedError
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool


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
