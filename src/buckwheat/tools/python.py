"""The `python` Tool plugin."""

import asyncio
import inspect
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints, override

from pydantic import BaseModel, PydanticSchemaGenerationError, ValidationError, create_model
from pydantic.errors import PydanticInvalidForJsonSchema
from pydantic_core import to_json

from buckwheat.exceptions import ConfigError, ToolFailedError, describe_error
from buckwheat.loader import load_function
from buckwheat.strict import StrictModel
from buckwheat.tools.base import Tool

# LangChain keeps these for itself: through an agent, a function may never get their values.
_FRAMEWORK_NAMES = frozenset({"config", "run_manager", "runtime", "self"})


@Tool.register_plugin("python")
class PythonTool(Tool):
    """A Tool that runs a Python function."""

    path: str
    """The Python function, as `module:function`."""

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
        """Check that the function can be used as a Tool.

        Raises:
            ConfigError: If the function cannot be used as a Tool.
        """
        self._build_schema()
        if not self.description:
            msg = f"Invalid 'path': {self.path!r} has no docstring"
            raise ConfigError(msg)

    @override
    async def _call(self, arguments: Mapping[str, Any]) -> str:
        function = self._load_function()
        arguments_model = self._build_arguments_model()
        try:
            parsed_arguments = arguments_model.model_validate(arguments)
        except ValidationError as error:
            msg = f"Cannot run tool: invalid arguments\n{error}"
            raise ToolFailedError(msg) from error
        except Exception as error:  # A check of an argument type crashed.
            msg = f"Cannot run tool (Caused by {describe_error(error)})"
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
            msg = f"Cannot run tool (Caused by {describe_error(error)})"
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
            msg = (
                f"Invalid 'path': {self.path!r} has a parameter with no JSON schema "
                f"(Caused by {describe_error(error, show_message=True)})"
            )
            raise ConfigError(msg) from error

    def _build_arguments_model(self) -> type[BaseModel]:
        function = self._load_function()
        try:
            type_hints = get_type_hints(function, include_extras=True)
            parameters = inspect.signature(function).parameters
        except Exception as error:
            msg = (
                f"Invalid 'path': cannot read the signature or type hints of {self.path!r} "
                f"(Caused by {describe_error(error, show_message=True)})"
            )
            raise ConfigError(msg) from error
        field_definitions: dict[str, Any] = {}
        for parameter_name, parameter in parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                msg = f"Invalid 'path': parameter {parameter_name!r} must be a named parameter"
                raise ConfigError(msg)
            if (
                parameter_name.startswith("_")
                or parameter_name in _FRAMEWORK_NAMES
                or hasattr(StrictModel, parameter_name)
            ):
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
            msg = (
                f"Invalid 'path': parameter types of {self.path!r} are not supported "
                f"(Caused by {describe_error(error, show_message=True)})"
            )
            raise ConfigError(msg) from error
