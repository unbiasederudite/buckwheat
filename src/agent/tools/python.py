"""A Tool that runs a Python function."""

import asyncio
import inspect
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints, override

from pydantic import BaseModel, PydanticSchemaGenerationError, ValidationError, create_model
from pydantic.errors import PydanticInvalidForJsonSchema
from pydantic_core import to_json

from agent.exceptions import ConfigError, ToolFailedError
from agent.loader import load_function
from agent.strict import StrictModel
from agent.tools.base import Tool


@Tool.register_plugin("python")
class PythonTool(Tool):
    """A tool that runs a Python function.

    Attributes:
        path: Path `module:function` of the function.
    """

    path: str

    @property
    @override
    def description(self) -> str:
        docstring = inspect.getdoc(self._load_function()) or ""
        return " ".join(docstring.partition("\n\n")[0].split())

    @property
    @override
    def input_schema(self) -> dict[str, Any]:
        return self._build_schema()

    @override
    def check_setup(self) -> None:
        """Load the function and describe its parameters to catch a function that cannot be a tool.

        Raises:
            ConfigError: If the path cannot be loaded or is not a function, the function has no
                docstring, or a parameter has no type hint, is not a named parameter, has a
                reserved name, or has a type with no JSON schema.
        """
        self._build_schema()
        if not self.description:
            msg = f"Invalid 'path': {self.path!r} has no docstring"
            raise ConfigError(msg)

    @override
    async def call(self, arguments: Mapping[str, Any]) -> str:
        function = self._load_function()
        arguments_model = self._build_arguments_model()
        try:
            parsed_arguments = arguments_model.model_validate(arguments)
        except ValidationError as error:
            msg = f"Invalid arguments of {self.path!r}:\n{error}"
            raise ToolFailedError(msg) from error
        keyword_arguments = {
            parameter_name: getattr(parsed_arguments, parameter_name)
            for parameter_name in arguments_model.model_fields
        }
        try:
            result = await asyncio.to_thread(function, **keyword_arguments)
            if inspect.isawaitable(result):
                result = await result
            return result if isinstance(result, str) else to_json(result).decode()
        except Exception as error:
            # Only the type: the model must not see text that may hold secrets. The cause has it.
            msg = f"Cannot run {self.path!r}: {type(error).__name__}"
            raise ToolFailedError(msg) from error

    def _load_function(self) -> Callable[..., Any]:
        function = load_function(self.path, "path")
        if not inspect.isroutine(function):
            msg = f"Invalid 'path': {self.path!r} must be a function"
            raise ConfigError(msg)
        return function

    def _build_schema(self) -> dict[str, Any]:
        try:
            return self._build_arguments_model().model_json_schema()
        except PydanticInvalidForJsonSchema as error:
            msg = f"Invalid 'path': {self.path!r} has a parameter with no JSON schema"
            raise ConfigError(msg) from error

    def _build_arguments_model(self) -> type[BaseModel]:
        function = self._load_function()
        try:
            type_hints = get_type_hints(function, include_extras=True)
            parameters = inspect.signature(function).parameters
        except Exception as error:
            msg = (
                f"Invalid 'path': cannot read the signature or type hints of {self.path!r}: {error}"
            )
            raise ConfigError(msg) from error
        field_definitions: dict[str, Any] = {}
        for parameter_name, parameter in parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                msg = f"Invalid 'path': parameter {parameter_name!r} must be a named parameter"
                raise ConfigError(msg)
            if parameter_name.startswith("_") or hasattr(StrictModel, parameter_name):
                msg = f"Invalid 'path': parameter {parameter_name!r} has a reserved name"
                raise ConfigError(msg)
            if parameter_name not in type_hints:
                msg = f"Invalid 'path': parameter {parameter_name!r} has no type hint"
                raise ConfigError(msg)
            default = ... if parameter.default is parameter.empty else parameter.default
            field_definitions[parameter_name] = (type_hints[parameter_name], default)
        try:
            return create_model(function.__name__, __base__=StrictModel, **field_definitions)
        except PydanticSchemaGenerationError as error:
            msg = f"Invalid 'path': parameter types of {self.path!r} are not supported: {error}"
            raise ConfigError(msg) from error
