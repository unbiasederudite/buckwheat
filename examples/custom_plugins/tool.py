"""A custom Tool that checks its arguments with a Pydantic model."""

from collections.abc import Mapping
from typing import Any, override

from pydantic import BaseModel, ConfigDict, ValidationError

from buckwheat import Tool, ToolFailedError


class ShoutArguments(BaseModel):
    """The arguments of `ShoutTool`: one model gives both the JSON schema and the check."""

    model_config = ConfigDict(hide_input_in_errors=True)

    word: str


class ShoutTool(Tool):
    """A Tool that writes a word in capitals."""

    @property
    @override
    def description(self) -> str:
        return "Write a word in capitals."

    @property
    @override
    def input_schema(self) -> dict[str, Any]:
        return ShoutArguments.model_json_schema()

    @override
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        try:
            parsed = ShoutArguments.model_validate(arguments)
        except ValidationError as error:
            msg = f"Cannot run tool: invalid arguments\n{error}"
            raise ToolFailedError(msg) from error
        return parsed.word.upper()
